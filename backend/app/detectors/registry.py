"""Loads detectors once and reports their status. A model that fails to load is
skipped; analysis continues with the remaining ones."""
from __future__ import annotations

import logging
import threading
import time
from typing import Any

import torch

from ..config import settings
from .models import AudioDetector, CalibratedFrameEnsemble, FaceDetector, ImageDetector

log = logging.getLogger("truesight.registry")


def make_face_model(repo: str):
    if "gend" in repo.lower():
        from .gend import GenDDetector

        return GenDDetector(repo)
    return ImageDetector(repo)


def make_audio_model(repo: str):
    if repo.startswith("wasitaigeneratedcom/"):
        from .tropa import TropaVoiceDetector

        return TropaVoiceDetector(repo)
    return AudioDetector(repo)


class Registry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state = "idle"  # idle | loading | ready | degraded | error
        self.face_detector: FaceDetector | None = None
        self.face_model = None
        self.frame_model: CalibratedFrameEnsemble | None = None
        self.audio_models: list = []
        self.status: dict[str, dict[str, Any]] = {}
        self.loaded_in: float | None = None
        self.device = "cpu"

    def _load(self, key: str, role: str, fn):
        self.status[key] = {"role": role, "state": "loading"}
        try:
            obj = fn()
            self.status[key] = {"role": role, "state": "ready"}
            return obj
        except Exception as exc:  # noqa: BLE001
            log.exception("Failed to load %s", key)
            self.status[key] = {"role": role, "state": "error", "error": str(exc)[:200]}
            return None

    def load(self) -> None:
        with self._lock:
            if self.state in {"ready", "degraded", "loading"}:
                return
            self.state = "loading"
        start = time.time()
        if settings.torch_threads > 0:
            torch.set_num_threads(settings.torch_threads)

        self.face_detector = self._load(
            "opencv/yunet", "Face localisation", lambda: FaceDetector(settings.model_dir, settings.yunet_url)
        )
        if settings.face_model:
            self.face_model = self._load(settings.face_model, "Face-forgery detector", lambda: make_face_model(settings.face_model))
        if settings.frame_models:
            self.frame_model = self._load(
                " + ".join(settings.frame_models),
                "AI-generated frame detector",
                lambda: CalibratedFrameEnsemble(settings.frame_models, settings.frame_coef, settings.frame_intercept),
            )
        self.audio_models = [
            m for repo in settings.audio_models
            if (m := self._load(repo, "Synthetic-voice detector", lambda r=repo: make_audio_model(r))) is not None
        ]
        self.device = self._place_on_device()
        self.loaded_in = round(time.time() - start, 1)

        ok = [s["state"] == "ready" for s in self.status.values()]
        if all(ok):
            self.state = "ready"
        elif self.audio_models or self.frame_model or self.face_model:
            self.state = "degraded"
        else:
            self.state = "error"
        log.info("Model registry %s in %.1fs", self.state, self.loaded_in)

    def _place_on_device(self) -> str:
        """Move every model to the GPU when available (DEVICE=auto|cuda|cpu)."""
        want = settings.device.lower()
        device = "cuda" if (want in {"auto", "cuda"} and torch.cuda.is_available()) else "cpu"
        if device == "cpu":
            return device
        try:
            for m in [self.face_model, self.frame_model, *self.audio_models]:
                if m is None:
                    continue
                if hasattr(m, "to"):
                    m.to(device)
                else:
                    m.model.to(device)
            log.info("Models placed on GPU: %s", torch.cuda.get_device_name(0))
            return device
        except Exception as exc:  # noqa: BLE001 - e.g. out of GPU memory: fall back to CPU
            log.warning("GPU placement failed (%s); using CPU.", exc)
            for m in [self.face_model, self.frame_model, *self.audio_models]:
                if m is not None:
                    (m if hasattr(m, "to") else m.model).to("cpu")
            torch.cuda.empty_cache()
            return "cpu"

    @property
    def video_ready(self) -> bool:
        return self.state in {"ready", "degraded"} and bool(self.frame_model or (self.face_model and self.face_detector))

    @property
    def audio_ready(self) -> bool:
        return self.state in {"ready", "degraded"} and bool(self.audio_models)

    def describe(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "loadedInSeconds": self.loaded_in,
            "device": self.device,
            "videoReady": self.video_ready,
            "audioReady": self.audio_ready,
            "models": [{"id": k, **v} for k, v in self.status.items()],
        }


registry = Registry()
