"""The analysis pipeline: decode -> run detectors -> fuse into one 0..100 score."""
from __future__ import annotations

import base64
import io
import logging
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

from .config import settings
from .detectors.registry import registry
from .media import MediaError, MediaInfo, audio_windows, decode_audio, rms_db, sample_video_frames

log = logging.getLogger("truesight.pipeline")

Progress = Callable[[str, int], None]

SILENCE_DB = -50.0
# Faces smaller than this, or detected with lower confidence, give unreliable forgery scores
# (benchmarks/results/diag_faces.json: 74-95% false positives on real faces under 96 px).
MIN_FACE_PX = 96
MIN_FACE_CONF = 0.9
FRAME_ONLY_MAX = 0.64
MODEL_LABELS = {
    "face": "Face manipulation",
    "frame": "AI-generated visuals",
    "audio": "Synthetic voice",
}


class AnalysisError(RuntimeError):
    """Raised when analysis cannot run (e.g. models unavailable)."""


def verdict_for(score: float) -> str:
    if score >= 0.65:
        return "likely_fake"
    if score >= 0.35:
        return "inconclusive"
    return "likely_real"


def aggregate(scores: list[float]) -> float:
    """Blend the mean with the most suspicious quartile so a short manipulated
    segment inside a long genuine clip still moves the score."""
    if not scores:
        return 0.0
    arr = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    top = arr[: max(1, int(np.ceil(arr.size / 4)))]
    return float(0.5 * arr.mean() + 0.5 * top.mean())


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-4), 1 - 1e-4)
    return math.log(p / (1 - p))


def _sigmoid(z: float) -> float:
    return 1 / (1 + math.exp(-max(-60.0, min(60.0, z))))


def calibrate_audio(raw: float) -> float:
    """Platt recalibration of the voice model, fit on Deepfake-Eval-2024 (benchmarks/calibrate.py)."""
    return _sigmoid(settings.audio_cal_a * _logit(raw) + settings.audio_cal_b)


def fuse_signals(raw: dict[str, float | None]) -> tuple[float, dict[str, float], float]:
    """Calibrated logistic fusion of raw detector outputs (fit in benchmarks/calibrate.py).

    z = b + c_face*logit(face) + c_frame*logit(frame) + logit(calibrated audio); missing signals add 0.
    Returns (P(fake), each active signal's share of the evidence, agreement 0..1).
    """
    contrib: dict[str, float] = {}
    if raw.get("face") is not None:
        contrib["face"] = settings.fusion_face * _logit(raw["face"])
    if raw.get("frame") is not None:
        contrib["frame"] = settings.fusion_frame * _logit(raw["frame"])
    if raw.get("audio") is not None:
        contrib["audio"] = _logit(calibrate_audio(raw["audio"]))
    if not contrib:
        return 0.5, {}, 0.0
    z = settings.fusion_intercept + sum(contrib.values())
    total = sum(abs(v) for v in contrib.values()) or 1.0
    shares = {k: abs(v) / total for k, v in contrib.items()}
    # Agreement: share of the evidence pointing the same way as the final call.
    direction = 1 if z >= 0 else -1
    agreement = sum(abs(v) for v in contrib.values() if v * direction >= 0) / total
    return _sigmoid(z), shares, agreement


def confidence_for(score: float, agreement: float, n_signals: int, duration: float) -> str:
    margin = abs(score - 0.5) * 2  # 0 at the boundary, 1 at the extremes
    value = 0.55 * margin + 0.35 * agreement + 0.10 * min(1.0, n_signals / 2)
    if duration < 3:
        value -= 0.15
    if value >= 0.7:
        return "high"
    if value >= 0.45:
        return "medium"
    return "low"


def _thumb(img: Image.Image, size: int = 176) -> str:
    img = img.convert("RGB")
    img.thumbnail((size, size))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _round(x: float) -> float:
    return round(float(x), 4)


# --------------------------------------------------------------------------- audio
def _trim_silence(audio: np.ndarray) -> tuple[np.ndarray, int, int, float]:
    """Drop leading/trailing silence. Returns (audio, voiced_windows, silent_windows, start_offset_s)."""
    windows = audio_windows(audio, 1.0, 10_000)
    flags = [rms_db(w) > SILENCE_DB for _, w in windows]
    voiced = sum(flags)
    if not voiced:
        return audio[:0], 0, len(flags), 0.0
    first = flags.index(True)
    last = len(flags) - 1 - flags[::-1].index(True)
    s, e = int(windows[first][0] * 16000), int(windows[last][0] * 16000) + 16000
    return audio[s:e], voiced, len(flags) - voiced, s / 16000


def _audio_signal(audio: np.ndarray, max_windows: int, progress: Progress | None, lo: int, hi: int) -> dict[str, Any] | None:
    trimmed, voiced, silent, offset = _trim_silence(audio)
    if voiced == 0 or trimmed.size < 16000 * 0.5:
        return None
    per_model: list[dict[str, Any]] = []
    results = []
    n = len(registry.audio_models)
    for i, model in enumerate(registry.audio_models):
        if progress:
            progress(f"Listening with voice model {i + 1}/{n}", lo + int((hi - lo) * i / max(n, 1)))
        res = model.score(trimmed, max_windows=max_windows)
        results.append(res)
        per_model.append({"model": model.repo, "score": _round(res["score"])})
    scores = [r["score"] for r in results]
    # The first configured model is the primary (best benchmarked); extra models are averaged in.
    clip = float(np.mean(scores))
    agreement = 1.0 - float(np.std(scores)) * 2 if n > 1 else 0.8
    timeline = [
        {"t": round(seg["start"] + offset, 2), "end": round(seg["end"] + offset, 2),
         "score": _round(calibrate_audio(seg["score"])), "raw": _round(seg["score"])}
        for seg in results[0]["segments"]
    ]
    return {
        "score": clip,
        "agreement": max(0.0, min(1.0, agreement)),
        "models": per_model,
        "timeline": timeline,
        "segments": len(timeline),
        "silentSegments": silent,
    }


def analyze_audio(path: Path, info: MediaInfo, progress: Progress) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not registry.audio_ready:
        raise AnalysisError("Voice detection models are still loading or unavailable. Please try again shortly.")
    progress("Decoding audio", 10)
    audio = decode_audio(path, settings.audio_max_seconds)
    if audio.size < 16000 * settings.min_seconds:
        raise MediaError("The audio is too short to analyse (minimum 1 second).")
    sig = _audio_signal(audio, settings.audio_max_windows, progress, 20, 92)
    if sig is None:
        raise MediaError("The audio appears to be silent, so there is no voice to analyse.")
    progress("Scoring", 95)
    raw = sig["score"]
    score = calibrate_audio(raw)
    notes = []
    if sig["silentSegments"]:
        notes.append(f"{sig['silentSegments']} silent segment(s) were skipped.")
    if info.duration < 3:
        notes.append("Very short clip: fewer than 3 seconds of speech lowers reliability.")
    signals = [{
        "key": "audio", "label": MODEL_LABELS["audio"], "score": _round(score), "raw": _round(raw), "weight": 1.0,
        "status": "ok", "detail": f"{sig['segments']} voiced segment(s) analysed by {len(sig['models'])} model(s)",
        "models": sig["models"],
    }]
    result = {
        "score": _round(score),
        "verdict": verdict_for(score),
        "confidence": confidence_for(score, sig["agreement"], len(sig["models"]), info.duration),
        "signals": signals,
        "timeline": [{"t": p["t"], "end": p["end"], "score": p["score"], "audio": p["score"]} for p in sig["timeline"]],
        "notes": notes,
    }
    return result, []


# --------------------------------------------------------------------------- video
def analyze_video(path: Path, info: MediaInfo, progress: Progress) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if not registry.video_ready:
        raise AnalysisError("Video detection models are still loading or unavailable. Please try again shortly.")
    count = int(min(settings.video_sample_frames, max(6, info.duration * 2)))
    progress("Extracting frames", 8)
    frames = sample_video_frames(path, count, info.duration)
    notes: list[str] = []

    # 1) Face localisation + face-swap classifier
    progress("Locating faces", 20)
    face_crops: list[tuple[int, Image.Image]] = []
    small_faces = 0
    if registry.face_detector and registry.face_model:
        for idx, (_, rgb) in enumerate(frames):
            for face in registry.face_detector.detect(rgb, max_faces=2, min_frac=0.0):
                if max(face["box"][2:]) < MIN_FACE_PX:
                    small_faces += 1
                    continue
                if face["score"] < MIN_FACE_CONF:
                    continue
                face_crops.append((idx, registry.face_detector.crop(rgb, face)))
    face_by_frame: dict[int, float] = {}
    crop_scores: list[float] = []
    if face_crops:
        progress(f"Inspecting {len(face_crops)} face crop(s)", 32)
        crop_scores = registry.face_model.predict([c for _, c in face_crops])
        for (idx, _), s in zip(face_crops, crop_scores):
            face_by_frame[idx] = max(face_by_frame.get(idx, 0.0), s)

    # 2) Whole-frame generator detector
    frame_scores: list[float] = []
    frame_clip: float | None = None
    if registry.frame_model:
        progress("Checking frames for AI generation", 50)
        pil_frames = [Image.fromarray(rgb) for _, rgb in frames]
        if hasattr(registry.frame_model, "score_clip"):
            frame_clip, frame_scores = registry.frame_model.score_clip(pil_frames)
        else:
            frame_scores = registry.frame_model.predict(pil_frames)
            frame_clip = aggregate(frame_scores)

    # 3) Soundtrack
    audio_sig = None
    if info.has_audio and registry.audio_models:
        progress("Analysing soundtrack", 68)
        try:
            audio = decode_audio(path, settings.video_max_seconds)
            if audio.size >= 16000 * settings.min_seconds:
                audio_sig = _audio_signal(audio, max(8, settings.audio_max_windows // 2), progress, 70, 90)
        except MediaError as exc:
            notes.append(f"Soundtrack skipped: {exc}")

    progress("Fusing signals", 94)
    signals: list[dict[str, Any]] = []
    face_frames = len(face_by_frame)
    if face_frames:
        # GenD protocol: average the per-frame fake probability (benchmarked this way).
        s = float(np.mean(list(face_by_frame.values())))
        signals.append({
            "key": "face", "label": MODEL_LABELS["face"], "score": _round(s), "raw": _round(s), "weight": 0,
            "status": "ok", "detail": f"{len(face_crops)} face crop(s) in {face_frames}/{len(frames)} frames",
            "models": [{"model": registry.face_model.repo, "score": _round(s)}],
        })
    else:
        signals.append({
            "key": "face", "label": MODEL_LABELS["face"], "score": None, "weight": 0, "status": "skipped",
            "detail": "Faces too small to analyse reliably" if small_faces else "No clear faces found in the sampled frames", "models": [],
        })
        if small_faces:
            notes.append("Faces were found but are too small (under 96 px) for reliable face-swap analysis, so that check was skipped.")
        else:
            notes.append("No faces were detected, so face-swap analysis was skipped. The score relies on whole-frame and audio checks.")
    if frame_scores and frame_clip is not None:
        s = frame_clip
        signals.append({
            "key": "frame", "label": MODEL_LABELS["frame"], "score": _round(s), "raw": _round(s), "weight": 0,
            "status": "ok", "detail": f"{len(frame_scores)} frames scanned for generator artefacts",
            "models": [{"model": registry.frame_model.repo, "score": _round(s)}],
        })
    if audio_sig:
        signals.append({
            "key": "audio", "label": MODEL_LABELS["audio"], "score": _round(calibrate_audio(audio_sig["score"])),
            "raw": _round(audio_sig["score"]), "weight": 0, "status": "ok",
            "detail": f"{audio_sig['segments']} voiced segment(s) in the soundtrack", "models": audio_sig["models"],
        })
    else:
        reason = "No audio track" if not info.has_audio else "Soundtrack is silent or too short"
        signals.append({
            "key": "audio", "label": MODEL_LABELS["audio"], "score": None, "weight": 0, "status": "skipped",
            "detail": reason, "models": [],
        })

    active = [s for s in signals if s["status"] == "ok"]
    if not active:
        raise AnalysisError("None of the detectors could analyse this video.")
    score, weights, agreement = fuse_signals({s["key"]: s["raw"] for s in active})
    if {s["key"] for s in active} == {"frame"} and score > FRAME_ONLY_MAX:
        # The AI-generation check alone (AUC ~0.79) is not reliable enough to call a clip fake:
        # capping cut false alarms on real footage from 10% to 6% at equal accuracy (benchmarks/REPORT.md).
        score = FRAME_ONLY_MAX
        notes.append("Only the AI-generation check could run (no usable faces or speech). It isn't reliable enough on its own to call this clip fake, so the result is capped at inconclusive.")
    for s in active:
        s["weight"] = round(weights.get(s["key"], 0.0), 3)

    # Per-timestamp visual timeline (+ nearest audio window).
    timeline = []
    audio_tl = audio_sig["timeline"] if audio_sig else []
    for idx, (t, _) in enumerate(frames):
        point: dict[str, Any] = {"t": t}
        if idx in face_by_frame:
            point["face"] = _round(face_by_frame[idx])
        if frame_scores:
            point["frame"] = _round(frame_scores[idx])
        seg = next((p for p in audio_tl if p["t"] <= t < p["end"]), None)
        if seg is not None:
            point["audio"] = seg["score"]
        point["score"] = _round(fuse_signals({
            "face": point.get("face"), "frame": point.get("frame"), "audio": seg["raw"] if seg else None,
        })[0])
        timeline.append(point)

    # Evidence thumbnails: most suspicious faces (or frames when no faces).
    evidence: list[dict[str, Any]] = []
    if face_crops:
        order = np.argsort(crop_scores)[::-1][:4]
        for i in order:
            idx, crop = face_crops[int(i)]
            evidence.append({"t": frames[idx][0], "score": _round(crop_scores[int(i)]), "kind": "face", "image": _thumb(crop)})
    elif frame_scores:
        order = np.argsort(frame_scores)[::-1][:4]
        for i in order:
            evidence.append({
                "t": frames[int(i)][0], "score": _round(frame_scores[int(i)]), "kind": "frame",
                "image": _thumb(Image.fromarray(frames[int(i)][1]), 240),
            })

    if info.duration < 3:
        notes.append("Very short clip: fewer than 3 seconds lowers reliability.")
    result = {
        "score": _round(score),
        "verdict": verdict_for(score),
        "confidence": confidence_for(score, agreement, len(active), info.duration),
        "signals": signals,
        "timeline": timeline,
        "notes": notes,
        "framesAnalysed": len(frames),
    }
    return result, evidence


def run_analysis(kind: str, path: Path, info: MediaInfo, progress: Progress) -> tuple[dict[str, Any], list[dict[str, Any]], int]:
    start = time.perf_counter()
    if kind == "video":
        result, evidence = analyze_video(path, info, progress)
    else:
        result, evidence = analyze_audio(path, info, progress)
    elapsed_ms = int((time.perf_counter() - start) * 1000)
    progress("Done", 100)
    return result, evidence, elapsed_ms
