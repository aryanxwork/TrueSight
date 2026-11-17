"""Model wrappers. Each returns a probability that the input is synthetic (0..1)."""
from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

log = logging.getLogger("truesight.models")

_FAKE_WORDS = ("fake", "deepfake", "spoof", "synthetic", "generated")
_REAL_WORDS = ("real", "bonafide", "bona-fide", "genuine", "human", "hum", "realism", "authentic", "natural")


def _fake_index(id2label: dict) -> int | None:
    """Map a model's labels to P(fake).

    Returns the fake class index (>= 0), None for single-logit sigmoid models, or
    -(real_idx + 1) for multi-class models (e.g. dalle/sd/real) where P(fake) = 1 - P(real).
    """
    labels = {int(k): str(v).lower() for k, v in id2label.items()}
    if len(labels) < 2:
        return None  # single-logit sigmoid model
    real = [i for i, n in labels.items() if any(w == n or n.startswith(w) for w in _REAL_WORDS)]
    if len(labels) > 2 and len(real) == 1:
        return -(real[0] + 1)
    for idx, name in labels.items():
        if any(w in name for w in _FAKE_WORDS) or name in {"ai", "artificial"}:
            return idx
    if len(real) == 1 and len(labels) == 2:
        return next(i for i in labels if i != real[0])
    raise ValueError(f"Cannot determine the 'fake' class from labels {labels}")


def _probs_to_fake(logits: torch.Tensor, fake_idx: int | None) -> list[float]:
    logits = logits.float()
    if fake_idx is None or logits.shape[-1] == 1:
        return torch.sigmoid(logits.reshape(-1)).tolist()
    probs = torch.softmax(logits, dim=-1)
    if fake_idx < 0:
        return (1.0 - probs[:, -fake_idx - 1]).tolist()
    return probs[:, fake_idx].tolist()


class AudioDetector:
    def __init__(self, repo: str) -> None:
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        self.repo = repo
        self.extractor = AutoFeatureExtractor.from_pretrained(repo)
        self.model = AutoModelForAudioClassification.from_pretrained(repo).eval()
        self.fake_idx = _fake_index(self.model.config.id2label)
        self.sr = int(getattr(self.extractor, "sampling_rate", 16000) or 16000)
        log.info("Loaded audio model %s (fake index=%s)", repo, self.fake_idx)

    @torch.inference_mode()
    def predict(self, windows: list[np.ndarray], batch_size: int = 8) -> list[float]:
        out: list[float] = []
        for i in range(0, len(windows), batch_size):
            batch = [w.astype(np.float32) for w in windows[i : i + batch_size]]
            inputs = self.extractor(batch, sampling_rate=self.sr, return_tensors="pt", padding=True)
            logits = self.model(**{k: v.to(self.model.device) for k, v in inputs.items()}).logits
            out.extend(_probs_to_fake(logits.cpu(), self.fake_idx))
        return out

    def score(self, audio: np.ndarray, max_windows: int | None = None, window_s: float = 4.0) -> dict:
        """Uniform interface shared with TropaVoiceDetector: clip score + per-window segments."""
        win = int(window_s * 16000)
        starts = list(range(0, max(1, audio.size - win // 2), win)) or [0]
        if max_windows and len(starts) > max_windows:
            starts = [starts[i] for i in np.unique(np.linspace(0, len(starts) - 1, max_windows).round().astype(int))]
        wins = [audio[s : s + win] for s in starts]
        probs = self.predict(wins)
        arr = np.sort(np.asarray(probs))[::-1]
        top = arr[: max(1, int(np.ceil(arr.size * 0.3)))]
        segments = [
            {"start": round(s / 16000, 2), "end": round(min(s + win, audio.size) / 16000, 2), "score": round(float(p), 4)}
            for s, p in zip(starts, probs)
        ]
        return {"score": float(0.5 * arr.mean() + 0.5 * top.mean()), "segments": segments}


class ImageDetector:
    def __init__(self, repo: str) -> None:
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.repo = repo
        self.processor = AutoImageProcessor.from_pretrained(repo)
        self.model = AutoModelForImageClassification.from_pretrained(repo).eval()
        self.fake_idx = _fake_index(self.model.config.id2label)
        log.info("Loaded image model %s (fake index=%s)", repo, self.fake_idx)

    @torch.inference_mode()
    def predict(self, images: list[Image.Image], batch_size: int = 8) -> list[float]:
        out: list[float] = []
        for i in range(0, len(images), batch_size):
            inputs = self.processor(images=[im.convert("RGB") for im in images[i : i + batch_size]], return_tensors="pt")
            logits = self.model(**{k: v.to(self.model.device) for k, v in inputs.items()}).logits
            out.extend(_probs_to_fake(logits.cpu(), self.fake_idx))
        return out


class FaceDetector:
    """OpenCV YuNet face detector with a Haar-cascade fallback."""

    BUNDLED = Path(__file__).resolve().parent.parent / "assets" / "face_detection_yunet_2023mar.onnx"

    def __init__(self, model_dir: Path, url: str) -> None:
        self.yunet = None
        self.haar = None
        path = self.BUNDLED if self.BUNDLED.exists() else model_dir / "face_detection_yunet_2023mar.onnx"
        try:
            if not path.exists():
                model_dir.mkdir(parents=True, exist_ok=True)
                log.info("Downloading YuNet face detector...")
                tmp = path.with_suffix(".part")
                for attempt in range(3):
                    try:
                        urllib.request.urlretrieve(url, tmp)  # noqa: S310 - fixed https URL from config
                        break
                    except OSError:
                        if attempt == 2:
                            raise
                tmp.replace(path)
            self.yunet = cv2.FaceDetectorYN.create(str(path), "", (320, 320), 0.75, 0.3, 50)
            self.name = "YuNet (OpenCV Zoo)"
        except Exception as exc:  # noqa: BLE001
            # OpenCV 5 dropped CascadeClassifier from the main package; only use it if present.
            if not hasattr(cv2, "CascadeClassifier"):
                raise RuntimeError(f"YuNet face detector unavailable: {exc}") from exc
            log.warning("YuNet unavailable (%s); using Haar cascade.", exc)
            self.haar = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
            self.name = "Haar cascade (OpenCV)"

    def detect(self, rgb: np.ndarray, max_faces: int = 3, min_frac: float = 0.06) -> list[dict]:
        """Return faces as dicts {box: (x, y, w, h), score, eyes: ((rx, ry), (lx, ly)) | None}, largest first."""
        h, w = rgb.shape[:2]
        min_side = max(32, int(min(h, w) * min_frac))
        faces_out: list[dict] = []
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if self.yunet is not None:
            self.yunet.setInputSize((w, h))
            _, faces = self.yunet.detect(bgr)
            if faces is not None:
                for f in faces:
                    x, y, bw, bh = (int(v) for v in f[:4])
                    if bw >= min_side and bh >= min_side:
                        eyes = ((float(f[4]), float(f[5])), (float(f[6]), float(f[7])))
                        faces_out.append({"box": (x, y, bw, bh), "score": float(f[-1]), "eyes": eyes})
        elif self.haar is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            for x, y, bw, bh in self.haar.detectMultiScale(gray, 1.1, 6, minSize=(min_side, min_side)):
                faces_out.append({"box": (int(x), int(y), int(bw), int(bh)), "score": 0.8, "eyes": None})
        faces_out.sort(key=lambda d: d["box"][2] * d["box"][3], reverse=True)
        return faces_out[:max_faces]

    @staticmethod
    def crop(rgb: np.ndarray, face: dict, scale: float = 1.3) -> Image.Image:
        """Eye-aligned square crop enlarged by `scale` (DeepfakeBench-style preprocessing)."""
        h, w = rgb.shape[:2]
        x, y, bw, bh = face["box"]
        cx, cy = x + bw / 2, y + bh / 2
        img = rgb
        if face.get("eyes"):
            (rx, ry), (lx, ly) = face["eyes"]
            angle = float(np.degrees(np.arctan2(ly - ry, lx - rx)))
            if abs(angle) > 1.0:
                m = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
                img = cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        side = max(bw, bh) * scale
        x0, y0 = int(round(cx - side / 2)), int(round(cy - side / 2))
        x1, y1 = int(round(cx + side / 2)), int(round(cy + side / 2))
        # Pad (reflect) instead of shifting so the face stays centred near borders.
        pad = max(0, -x0, -y0, x1 - w, y1 - h)
        if pad:
            img = cv2.copyMakeBorder(img, pad, pad, pad, pad, cv2.BORDER_REFLECT)
            x0, y0, x1, y1 = x0 + pad, y0 + pad, x1 + pad, y1 + pad
        return Image.fromarray(np.ascontiguousarray(img[y0:y1, x0:x1]))


class CalibratedFrameEnsemble:
    """AI-generated-frame signal: several image detectors fused by logistic calibration.

    p(fake) = sigmoid(intercept + sum_k coef_k * mean_frames(logit p_k)).
    Coefficients were fit on benchmarks/results/frame_ensemble.json (out-of-fold AUC reported there).
    """

    def __init__(self, repos: list[str], coef: list[float], intercept: float) -> None:
        if len(repos) != len(coef):
            raise ValueError("FRAME_MODEL and FRAME_COEF must have the same length")
        self.members = [ImageDetector(r) for r in repos]
        self.coef = coef
        self.intercept = intercept
        self.repo = " + ".join(repos)

    def to(self, device: str) -> "CalibratedFrameEnsemble":
        for m in self.members:
            m.model.to(device)
        return self

    @staticmethod
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(p / (1 - p))

    def _combine(self, member_logits: list[np.ndarray]) -> np.ndarray:
        z = self.intercept + sum(c * lg for c, lg in zip(self.coef, member_logits))
        return 1 / (1 + np.exp(-z))

    def score_clip(self, images: list[Image.Image]) -> tuple[float, list[float]]:
        """Returns (clip probability, per-frame probabilities for the timeline)."""
        logits = [self._logit(np.asarray(m.predict(images))) for m in self.members]
        clip = float(self._combine([lg.mean(keepdims=True) for lg in logits])[0])
        per_frame = self._combine(logits).tolist()
        return clip, per_frame

    def predict(self, images: list[Image.Image]) -> list[float]:
        return self.score_clip(images)[1]
