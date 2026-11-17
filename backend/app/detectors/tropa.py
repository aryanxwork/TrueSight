"""tropa-voice-mini AI-voice detector by wasitaigenerated (Apache-2.0).
https://huggingface.co/wasitaigeneratedcom/ai-voice-detector-small

Architecture vendored from the repo's detector.py (XLS-R-300M backbone + layer-gated
attentive-statistics head) so we never execute remote code. Scoring follows the
published serving config: 6 s windows, 3 s hop, top-30% logit pooling, Platt calibration.
"""
from __future__ import annotations

import json
import logging
import math

import numpy as np
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

log = logging.getLogger("truesight.tropa")
SR = 16000


class _AttentiveStatsPool(nn.Module):
    def __init__(self, dim: int, bottleneck: int = 128):
        super().__init__()
        self.att = nn.Sequential(nn.Linear(dim, bottleneck), nn.Tanh(), nn.Linear(bottleneck, 1))

    def forward(self, x):
        w = torch.softmax(self.att(x).float(), dim=1).to(x.dtype)
        mu = (w * x).sum(1)
        sd = ((w * x * x).sum(1) - mu * mu).clamp(min=1e-5).sqrt()
        return torch.cat([mu, sd], -1)


class _SLSHead(nn.Module):
    def __init__(self, dim: int, hidden: int = 256):
        super().__init__()
        self.gate = nn.Linear(dim, 1)
        self.proj = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU())
        self.pool = _AttentiveStatsPool(hidden)
        self.cls = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.GELU(), nn.Dropout(0.0), nn.Linear(hidden, 1))

    def forward(self, hs):  # hs: [L, B, T, D]
        w = torch.softmax(self.gate(hs.mean(2)).float(), dim=0).to(hs.dtype)
        x = self.proj((w.unsqueeze(2) * hs).sum(0))
        return self.cls(self.pool(x)).squeeze(-1)


class _Model(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        from transformers import Wav2Vec2Config, Wav2Vec2Model

        bc = dict(cfg["backbone_config"])
        bc["layerdrop"] = 0.0
        bc["apply_spec_augment"] = False
        self.ssl = Wav2Vec2Model(Wav2Vec2Config(**bc))
        self.head = _SLSHead(bc["hidden_size"], cfg["head_hidden"])

    def forward(self, wav):
        wav = (wav - wav.mean(1, keepdim=True)) / (wav.std(1, keepdim=True) + 1e-7)
        hs = torch.stack(self.ssl(wav, output_hidden_states=True).hidden_states)
        return self.head(hs)


class TropaVoiceDetector:
    def __init__(self, repo: str = "wasitaigeneratedcom/ai-voice-detector-small") -> None:
        self.repo = repo
        cfg = json.load(open(hf_hub_download(repo, "config.json"), encoding="utf-8"))
        self.head_cfg = json.load(open(hf_hub_download(repo, "serving_head.json"), encoding="utf-8"))
        model = _Model(cfg)
        model.load_state_dict(load_file(hf_hub_download(repo, "model.safetensors")))
        self.model = model.eval()
        self.win = int(self.head_cfg["window_seconds"] * SR)
        self.hop = int(self.head_cfg["hop_seconds"] * SR)
        log.info("Loaded voice detector %s", repo)

    def to(self, device: str) -> "TropaVoiceDetector":
        self.model.to(device)
        return self

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def calibrate(self, logit: float) -> float:
        c = self.head_cfg["calibration"]
        return 1 / (1 + math.exp(-(c["a"] * logit + c["b"])))

    def _windows(self, x: np.ndarray) -> tuple[np.ndarray, list[int]]:
        if x.size <= self.win:
            if x.size < SR // 10:
                x = np.tile(x, SR // 10 // max(1, x.size) + 1)[: SR // 10]
            return x[None], [0]
        starts = list(range(0, x.size - self.win + 1, self.hop))
        if starts[-1] != x.size - self.win:
            starts.append(x.size - self.win)
        return np.stack([x[s : s + self.win] for s in starts]), starts

    @torch.inference_mode()
    def score(self, audio: np.ndarray, batch_size: int = 8, max_windows: int | None = None) -> dict:
        """audio: 16 kHz mono float32. Returns calibrated clip score + per-window segments."""
        x = np.asarray(audio, dtype=np.float32)
        w, starts = self._windows(x)
        if max_windows and len(starts) > max_windows:
            idx = np.unique(np.linspace(0, len(starts) - 1, max_windows).round().astype(int))
            w, starts = w[idx], [starts[i] for i in idx]
        logits = []
        for i in range(0, len(w), batch_size):
            logits.append(self.model(torch.from_numpy(w[i : i + batch_size]).to(self.device)).float().cpu())
        lg = torch.cat(logits).numpy()
        k = max(1, math.ceil(self.head_cfg["topk_fraction"] * lg.size))
        clip_score = self.calibrate(float(np.sort(lg)[-k:].mean()))
        segments = [
            {"start": round(s / SR, 2), "end": round(min(s + self.win, x.size) / SR, 2), "score": round(self.calibrate(float(l)), 4)}
            for s, l in zip(starts, lg)
        ]
        return {"score": clip_score, "segments": segments}
