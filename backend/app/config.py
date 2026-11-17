"""Central configuration. Every value can be overridden with an environment variable."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = BACKEND_DIR.parent

# Load backend/.env first, then a root .env (neither is required).
load_dotenv(BACKEND_DIR / ".env")
load_dotenv(ROOT_DIR / ".env")


def _int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


def _list(name: str, default: str) -> list[str]:
    return [item.strip() for item in os.getenv(name, default).split(",") if item.strip()]


MB = 1024 * 1024


@dataclass(frozen=True)
class Settings:
    # --- Database -----------------------------------------------------------
    mongodb_uri: str = os.getenv("MONGODB_URI", "").strip()
    mongodb_db: str = os.getenv("MONGODB_DB", "truesight")
    # Results are auto-deleted after this many days (MongoDB TTL index). 0 disables.
    result_ttl_days: int = _int("RESULT_TTL_DAYS", 30)

    # --- Upload limits ------------------------------------------------------
    video_max_bytes: int = _int("VIDEO_MAX_MB", 50) * MB
    video_max_seconds: float = _float("VIDEO_MAX_SECONDS", 120)
    audio_max_bytes: int = _int("AUDIO_MAX_MB", 25) * MB
    audio_max_seconds: float = _float("AUDIO_MAX_SECONDS", 300)
    min_seconds: float = _float("MIN_SECONDS", 1.0)

    # --- Analysis budget ----------------------------------------------------
    video_sample_frames: int = _int("VIDEO_SAMPLE_FRAMES", 16)
    audio_window_seconds: float = _float("AUDIO_WINDOW_SECONDS", 4.0)
    audio_max_windows: int = _int("AUDIO_MAX_WINDOWS", 30)
    max_queue: int = _int("MAX_QUEUE", 20)

    # --- Models (Hugging Face repo ids) -------------------------------------
    # Defaults are the winners of benchmarks/REPORT.md. Set a variable to "" to disable that signal.
    face_model: str = os.getenv("FACE_MODEL", "HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF")
    # Comma-separated detectors combined with logistic calibration (FRAME_COEF / FRAME_INTERCEPT).
    frame_models: list[str] = field(
        default_factory=lambda: _list(
            "FRAME_MODEL",
            "buildborderless/CommunityForensics-DeepfakeDet-ViT,dima806/ai_vs_human_generated_image_detection",
        )
    )
    frame_coef: list[float] = field(default_factory=lambda: [float(x) for x in _list("FRAME_COEF", "0.2574,0.6912")])
    frame_intercept: float = _float("FRAME_INTERCEPT", 3.8328)

    # --- Calibrated fusion (benchmarks/calibrate.py -> results/calibration.json) ---
    audio_cal_a: float = _float("AUDIO_CAL_A", 0.5488)
    audio_cal_b: float = _float("AUDIO_CAL_B", -0.5689)
    fusion_intercept: float = _float("FUSION_INTERCEPT", 0.2057)
    fusion_face: float = _float("FUSION_FACE", 1.5974)
    fusion_frame: float = _float("FUSION_FRAME", 0.9349)
    audio_models: list[str] = field(
        default_factory=lambda: _list("AUDIO_MODELS", "wasitaigeneratedcom/ai-voice-detector-small")
    )
    yunet_url: str = os.getenv(
        "YUNET_URL",
        "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    )
    model_dir: Path = Path(os.getenv("MODEL_DIR", str(BACKEND_DIR / "models")))
    preload_models: bool = os.getenv("PRELOAD_MODELS", "true").lower() in {"1", "true", "yes"}
    torch_threads: int = _int("TORCH_THREADS", 0)  # 0 = let torch decide
    device: str = os.getenv("DEVICE", "auto")  # auto | cpu | cuda

    # --- HTTP ---------------------------------------------------------------
    cors_origins: list[str] = field(default_factory=lambda: _list("CORS_ORIGINS", "*"))
    rate_limit_per_hour: int = _int("RATE_LIMIT_PER_HOUR", 30)
    static_dir: Path = Path(os.getenv("STATIC_DIR", str(ROOT_DIR / "frontend" / "dist")))
    tmp_dir: Path = Path(os.getenv("TMP_DIR", str(BACKEND_DIR / ".tmp")))


settings = Settings()

VIDEO_EXTENSIONS = {".mp4", ".mov", ".webm", ".mkv", ".avi", ".m4v"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".weba", ".webm"}
