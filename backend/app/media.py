"""Media probing and decoding with PyAV (bundles FFmpeg, no system install needed)."""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import av
import numpy as np

log = logging.getLogger("truesight.media")

TARGET_SR = 16_000
MAX_FRAME_SIDE = 1920


class MediaError(ValueError):
    """A user-facing validation/decoding error (returned as HTTP 422)."""


@dataclass
class MediaInfo:
    duration: float
    has_video: bool
    has_audio: bool
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    video_codec: str | None = None
    audio_codec: str | None = None
    container: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _open(path: Path):
    try:
        return av.open(str(path), mode="r")
    except Exception as exc:  # noqa: BLE001
        log.info("PyAV could not open %s: %s", path.name, exc)
        raise MediaError("We couldn't read this file. It may be corrupted or not a real audio/video file.") from exc


def _real_video_streams(container) -> list:
    # Attached pictures (e.g. MP3 cover art) show up as video streams; ignore them.
    streams = []
    for s in container.streams.video:
        disposition = getattr(s, "disposition", None)
        attached = False
        try:
            attached = bool(disposition and (disposition & av.stream.Disposition.attached_pic))
        except Exception:  # noqa: BLE001
            attached = False
        if not attached:
            streams.append(s)
    return streams


def _duration(container, streams) -> float:
    if container.duration and container.duration > 0:
        return float(container.duration) / av.time_base
    best = 0.0
    for s in streams:
        if s.duration and s.time_base:
            best = max(best, float(s.duration * s.time_base))
    if best > 0:
        return best
    # Last resort (e.g. browser-recorded WebM without duration metadata): scan packets.
    last = 0.0
    for packet in container.demux(*streams):
        if packet.pts is not None and packet.time_base:
            last = max(last, float((packet.pts + (packet.duration or 0)) * packet.time_base))
    return last


def probe(path: Path) -> MediaInfo:
    container = _open(path)
    try:
        vstreams = _real_video_streams(container)
        astreams = list(container.streams.audio)
        if not vstreams and not astreams:
            raise MediaError("This file has no audio or video track.")
        info = MediaInfo(
            duration=0.0,
            has_video=bool(vstreams),
            has_audio=bool(astreams),
            container=getattr(container.format, "name", None),
        )
        if vstreams:
            vs = vstreams[0]
            cc = vs.codec_context
            info.width, info.height = int(cc.width or 0), int(cc.height or 0)
            rate = vs.average_rate or vs.guessed_rate
            info.fps = round(float(rate), 2) if rate else None
            info.video_codec = cc.name
        if astreams:
            info.audio_codec = astreams[0].codec_context.name
        info.duration = round(_duration(container, vstreams + astreams), 2)
        return info
    except MediaError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise MediaError("We couldn't read this file's streams. It may be corrupted.") from exc
    finally:
        container.close()


def decode_audio(path: Path, max_seconds: float | None = None) -> np.ndarray:
    """Decode the first audio track to 16 kHz mono float32 in [-1, 1]."""
    container = _open(path)
    try:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32)
        stream = container.streams.audio[0]
        stream.thread_type = "AUTO"
        resampler = av.AudioResampler(format="flt", layout="mono", rate=TARGET_SR)
        chunks: list[np.ndarray] = []
        total = 0
        limit = int(max_seconds * TARGET_SR) if max_seconds else None

        def _push(frames) -> None:
            nonlocal total
            for f in frames or []:
                arr = f.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                chunks.append(arr)
                total += arr.size

        for frame in container.decode(stream):
            _push(resampler.resample(frame))
            if limit and total >= limit:
                break
        _push(resampler.resample(None))  # flush
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        audio = np.concatenate(chunks)
        if limit:
            audio = audio[:limit]
        return np.nan_to_num(np.clip(audio, -1.0, 1.0)).astype(np.float32)
    except MediaError:
        raise
    except Exception as exc:  # noqa: BLE001
        log.exception("Audio decode failed")
        raise MediaError("The audio track could not be decoded.") from exc
    finally:
        container.close()


def _to_rgb(frame) -> np.ndarray:
    w, h = frame.width, frame.height
    scale = min(1.0, MAX_FRAME_SIDE / max(w, h))
    if scale < 1.0:
        frame = frame.reformat(width=int(w * scale) // 2 * 2, height=int(h * scale) // 2 * 2)
    return frame.to_ndarray(format="rgb24")


def sample_video_frames(path: Path, count: int, duration: float) -> list[tuple[float, np.ndarray]]:
    """Return up to `count` (timestamp, RGB frame) pairs spread evenly across the clip."""
    count = max(1, count)
    span = max(duration, 0.1)
    targets = [span * (i + 0.5) / count for i in range(count)]
    frames = _sample_by_seek(path, targets)
    if len(frames) < max(1, count // 2):
        log.info("Seek sampling returned %d frames; falling back to sequential decode.", len(frames))
        frames = _sample_sequential(path, targets)
    if not frames:
        raise MediaError("No frames could be decoded from this video.")
    return frames


def _sample_by_seek(path: Path, targets: list[float]) -> list[tuple[float, np.ndarray]]:
    out: list[tuple[float, np.ndarray]] = []
    container = _open(path)
    try:
        vs = _real_video_streams(container)[0]
        vs.thread_type = "AUTO"
        tb = vs.time_base
        start = float(vs.start_time * tb) if (vs.start_time is not None and tb) else 0.0
        for t in targets:
            try:
                container.seek(int((t + start) / tb), stream=vs, backward=True)
                for decoded, frame in enumerate(container.decode(vs)):
                    ft = (frame.time or 0.0) - start
                    if ft >= t - 0.05 or decoded > 400:
                        out.append((round(max(ft, 0.0), 2), _to_rgb(frame)))
                        break
            except Exception as exc:  # noqa: BLE001
                log.debug("seek to %.2fs failed: %s", t, exc)
    except Exception as exc:  # noqa: BLE001
        log.info("Seek sampling failed: %s", exc)
    finally:
        container.close()
    # Drop duplicates (seeking can land on the same keyframe twice).
    seen, unique = set(), []
    for ts, img in out:
        if ts not in seen:
            seen.add(ts)
            unique.append((ts, img))
    return unique


def _sample_sequential(path: Path, targets: list[float]) -> list[tuple[float, np.ndarray]]:
    out: list[tuple[float, np.ndarray]] = []
    container = _open(path)
    try:
        vs = _real_video_streams(container)[0]
        vs.thread_type = "AUTO"
        idx = 0
        start = None
        for frame in container.decode(vs):
            ft = frame.time or 0.0
            start = ft if start is None else start
            rel = ft - start
            if idx < len(targets) and rel >= targets[idx] - 0.05:
                out.append((round(rel, 2), _to_rgb(frame)))
                idx += 1
                while idx < len(targets) and rel >= targets[idx]:
                    idx += 1
            if idx >= len(targets):
                break
    except Exception as exc:  # noqa: BLE001
        log.info("Sequential sampling failed: %s", exc)
    finally:
        container.close()
    return out


def audio_windows(audio: np.ndarray, window_s: float, max_windows: int) -> list[tuple[float, np.ndarray]]:
    """Split audio into fixed windows (start_time, samples), evenly subsampled to max_windows."""
    win = int(window_s * TARGET_SR)
    if audio.size == 0:
        return []
    if audio.size <= win:
        return [(0.0, audio)]
    n = math.ceil(audio.size / win)
    starts = [i * win for i in range(n)]
    # Merge a short tail into a final full-length window ending at the clip's end.
    if audio.size - starts[-1] < win // 2:
        starts[-1] = audio.size - win
    if len(starts) > max_windows:
        pick = np.linspace(0, len(starts) - 1, max_windows).round().astype(int)
        starts = [starts[i] for i in sorted(set(pick.tolist()))]
    return [(round(s / TARGET_SR, 2), audio[s : s + win]) for s in starts]


def rms_db(x: np.ndarray) -> float:
    if x.size == 0:
        return -120.0
    rms = float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))
    return 20 * math.log10(max(rms, 1e-9))
