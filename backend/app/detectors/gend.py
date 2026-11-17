"""GenD face-forgery detector (Yermakov et al., "Deepfake Detection that Generalizes
Across Benchmarks", WACV 2026 - https://arxiv.org/abs/2508.06248, MIT licence).

A frozen CLIP ViT-L/14 vision tower whose LayerNorms were tuned on FaceForensics++,
followed by an L2-normalised linear head. We rebuild the architecture with plain
`transformers` classes instead of executing the repo's remote code.
"""
from __future__ import annotations

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from PIL import Image
from safetensors.torch import load_file

log = logging.getLogger("truesight.gend")

CLIP_REPO = "openai/clip-vit-large-patch14"


class _GenD(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from transformers import CLIPVisionConfig, CLIPVisionModel

        cfg = CLIPVisionConfig.from_pretrained(CLIP_REPO)
        model = CLIPVisionModel(cfg)
        # transformers <5 wraps the tower in `.vision_model`; v5 flattened it.
        self.vision = getattr(model, "vision_model", model)
        self.linear = nn.Linear(cfg.hidden_size, 2)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        feats = self.vision(pixel_values=pixel_values).pooler_output
        return self.linear(F.normalize(feats, p=2, dim=1))


class GenDDetector:
    """Returns P(fake) for aligned face crops."""

    def __init__(self, repo: str = "yermandy/GenD_CLIP_L_14") -> None:
        from transformers import CLIPImageProcessor

        self.repo = repo
        self.processor = CLIPImageProcessor.from_pretrained(CLIP_REPO)
        model = _GenD()
        state = load_file(hf_hub_download(repo, "model.safetensors"))
        mapped = {}
        for k, v in state.items():
            if k.startswith("feature_extractor.vision_model."):
                mapped["vision." + k[len("feature_extractor.vision_model."):]] = v
            elif k.startswith("model.linear."):
                mapped["linear." + k[len("model.linear."):]] = v
            # feature_extractor.visual_projection is unused by GenD's forward pass.
        missing, unexpected = model.load_state_dict(mapped, strict=False)
        missing = [m for m in missing if not m.endswith("position_ids")]
        if missing or unexpected:
            raise RuntimeError(f"GenD weights mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        self.model = model.eval()
        log.info("Loaded GenD detector %s", repo)

    def to(self, device: str) -> "GenDDetector":
        self.model.to(device)
        return self

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    @torch.inference_mode()
    def predict(self, images: list[Image.Image], batch_size: int = 16) -> list[float]:
        out: list[float] = []
        for i in range(0, len(images), batch_size):
            px = self.processor(images=[im.convert("RGB") for im in images[i : i + batch_size]], return_tensors="pt")["pixel_values"]
            logits = self.model(px.to(self.device))
            out.extend(torch.softmax(logits.float(), dim=-1)[:, 1].tolist())
        return out
