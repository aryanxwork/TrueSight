"""Benchmark candidate deepfake detectors on held-out public datasets.

    python bench.py audio   [--limit N]   # Deepfake-Eval-2024 + ASVspoof2019 LA
    python bench.py faces                  # Celeb-DF v2 face frames (cross-dataset)
    python bench.py ffpp                   # FaceForensics++ c23 test videos (full face pipeline)
    python bench.py aigen                  # fully AI-generated videos vs real footage (frame models)

Results are appended to results/<suite>.json and printed as a table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
RESULTS = HERE / "results"
sys.path.insert(0, str(HERE.parent / "backend"))

from app.detectors.gend import GenDDetector  # noqa: E402
from app.detectors.models import AudioDetector, FaceDetector, ImageDetector  # noqa: E402
from app.detectors.tropa import TropaVoiceDetector  # noqa: E402
from app.media import decode_audio, probe, sample_video_frames  # noqa: E402
from app.pipeline import aggregate  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MAX_AUDIO_S = 60.0


# ----------------------------------------------------------------- metrics
def eer(y: np.ndarray, s: np.ndarray) -> tuple[float, float]:
    fpr, tpr, thr = roc_curve(y, s)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thr[i])


def metrics(y: list[int], s: list[float]) -> dict:
    y_, s_ = np.asarray(y), np.asarray(s, dtype=float)
    pred = (s_ >= 0.5).astype(int)
    e, t = eer(y_, s_)
    return {
        "n": int(len(y_)), "n_fake": int(y_.sum()),
        "auc": round(float(roc_auc_score(y_, s_)), 4),
        "eer": round(e, 4), "eer_threshold": round(t, 4),
        "acc@0.5": round(float(accuracy_score(y_, pred)), 4),
        "bal_acc@0.5": round(float(balanced_accuracy_score(y_, pred)), 4),
        "precision@0.5": round(float(precision_score(y_, pred, zero_division=0)), 4),
        "recall@0.5": round(float(recall_score(y_, pred, zero_division=0)), 4),
        "f1@0.5": round(float(f1_score(y_, pred, zero_division=0)), 4),
        "bal_acc@eer": round(float(balanced_accuracy_score(y_, (s_ >= t).astype(int))), 4),
    }


def save(suite: str, rows: list[dict]) -> None:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{suite}.json"
    old = json.loads(path.read_text()) if path.exists() else []
    keyed = {(r["model"], r["dataset"]): r for r in old}
    for r in rows:
        keyed[(r["model"], r["dataset"])] = r
    path.write_text(json.dumps(list(keyed.values()), indent=1))
    print(f"\n{'model':58} {'dataset':16} {'AUC':>6} {'EER':>6} {'Acc':>6} {'BAcc':>6} {'F1':>6} {'ms/item':>8}")
    for r in sorted(keyed.values(), key=lambda r: (r["dataset"], -r["auc"])):
        print(f"{r['model'][:58]:58} {r['dataset'][:16]:16} {r['auc']:6.3f} {r['eer']:6.3f} {r['acc@0.5']:6.3f} "
              f"{r['bal_acc@0.5']:6.3f} {r['f1@0.5']:6.3f} {r.get('ms_per_item', 0):8.0f}")


def load_manifest(name: str, limit: int | None = None) -> list[dict]:
    items = json.loads((DATA / f"{name}_manifest.json").read_text())
    if limit:
        fake = [i for i in items if i["label"] == 1][: limit // 2]
        real = [i for i in items if i["label"] == 0][: limit // 2]
        items = fake + real
    return items


# ------------------------------------------------------------------- audio
class HFAudioAdapter:
    def __init__(self, repo: str):
        self.name = repo
        self.det = AudioDetector(repo)
        self.det.model.to(DEVICE)
        self.win = 4 * 16000

    @torch.inference_mode()
    def __call__(self, audio: np.ndarray) -> float:
        wins = [audio[i : i + self.win] for i in range(0, max(1, audio.size - self.win // 2), self.win)] or [audio]
        wins = [w for w in wins if w.size > 1600] or [audio]
        probs = []
        for i in range(0, len(wins), 8):
            batch = wins[i : i + 8]
            inputs = self.det.extractor(batch, sampling_rate=16000, return_tensors="pt", padding=True)
            logits = self.det.model(**{k: v.to(DEVICE) for k, v in inputs.items()}).logits
            from app.detectors.models import _probs_to_fake
            probs += _probs_to_fake(logits.cpu(), self.det.fake_idx)
        return aggregate(probs)


class TropaAdapter:
    name = "wasitaigeneratedcom/ai-voice-detector-small"

    def __init__(self):
        self.det = TropaVoiceDetector().to(DEVICE)

    def __call__(self, audio: np.ndarray) -> float:
        return self.det.score(audio)["score"]


# Note: lab260/Spectra-AASIST was not benchmarked — it can only be loaded by executing
# the repository's own model.py, which we avoid for supply-chain safety.

AUDIO_MODELS = {
    "tropa": TropaAdapter,
    "garystafford": lambda: HFAudioAdapter("garystafford/wav2vec2-deepfake-voice-detector"),
    "gustking": lambda: HFAudioAdapter("Gustking/wav2vec2-large-xlsr-deepfake-audio-classification"),
    "melody": lambda: HFAudioAdapter("MelodyMachine/Deepfake-audio-detection-V2"),
    "mothecreator": lambda: HFAudioAdapter("mo-thecreator/Deepfake-audio-detection"),
}


def bench_audio(models: list[str], limit: int | None) -> None:
    datasets = {}
    for name in ["df24", "asv19"]:
        if not (DATA / f"{name}_manifest.json").exists():
            print("missing dataset", name)
            continue
        items = load_manifest(name, limit)
        clips = []
        for it in items:
            try:
                a = decode_audio(DATA / it["path"], MAX_AUDIO_S)
                if a.size >= 16000 * 0.5:
                    clips.append((a, it["label"]))
            except Exception as exc:  # noqa: BLE001
                print("decode fail", it["path"], exc)
        datasets[name] = clips
        print(f"{name}: {len(clips)} clips, {sum(c[1] for c in clips)} fake, {sum(c[0].size for c in clips) / 16000 / 60:.1f} min")
    for key in models:
        try:
            adapter = AUDIO_MODELS[key]()
        except Exception as exc:  # noqa: BLE001
            print(f"!! could not load {key}: {exc}")
            continue
        rows = []
        for dname, clips in datasets.items():
            ys, ss = [], []
            t0 = time.perf_counter()
            for a, y in clips:
                ss.append(float(adapter(a)))
                ys.append(y)
            ms = (time.perf_counter() - t0) * 1000 / max(1, len(clips))
            rows.append({"model": adapter.name, "dataset": dname, "ms_per_item": round(ms), **metrics(ys, ss), "scores": [round(s, 4) for s in ss], "labels": ys})
            print(f"  {adapter.name} on {dname}: AUC {rows[-1]['auc']:.3f} EER {rows[-1]['eer']:.3f}")
        save("audio", rows)
        del adapter
        torch.cuda.empty_cache()


# -------------------------------------------------------------------- faces
class HFImageAdapter:
    def __init__(self, repo: str):
        self.name = repo
        self.det = ImageDetector(repo)
        self.det.model.to(DEVICE)

    @torch.inference_mode()
    def __call__(self, images: list[Image.Image]) -> list[float]:
        from app.detectors.models import _probs_to_fake

        out = []
        for i in range(0, len(images), 32):
            inputs = self.det.processor(images=images[i : i + 32], return_tensors="pt")
            logits = self.det.model(**{k: v.to(DEVICE) for k, v in inputs.items()}).logits
            out += _probs_to_fake(logits.cpu(), self.det.fake_idx)
        return out


class GenDAdapter:
    def __init__(self, repo: str):
        self.name = repo
        self.det = GenDDetector(repo).to(DEVICE)

    def __call__(self, images: list[Image.Image]) -> list[float]:
        return self.det.predict(images, batch_size=32)


FACE_MODELS = {
    "gend": lambda: GenDAdapter("yermandy/GenD_CLIP_L_14"),
    "gend_hoopit": lambda: GenDAdapter("HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF"),
    "prithiv_v2": lambda: HFImageAdapter("prithivMLmods/Deep-Fake-Detector-v2-Model"),
    "dima806": lambda: HFImageAdapter("dima806/deepfake_vs_real_image_detection"),
    "wvolf": lambda: HFImageAdapter("Wvolf/ViT_Deepfake_Detection"),
    "prithiv_siglip": lambda: HFImageAdapter("prithivMLmods/deepfake-detector-model-v1"),
    "communityforensics": lambda: HFImageAdapter("buildborderless/CommunityForensics-DeepfakeDet-ViT"),
}

FRAME_MODELS = {
    "communityforensics": lambda: HFImageAdapter("buildborderless/CommunityForensics-DeepfakeDet-ViT"),
    "ateeqq": lambda: HFImageAdapter("Ateeqq/ai-vs-human-image-detector"),
    "haywoodsloan": lambda: HFImageAdapter("haywoodsloan/ai-image-detector-deploy"),
    "umm_maybe": lambda: HFImageAdapter("umm-maybe/AI-image-detector"),
    "smogy": lambda: HFImageAdapter("Smogy/SMOGY-Ai-images-detector"),
    "nyuad": lambda: HFImageAdapter("NYUAD-ComNets/NYUAD_AI-generated_images_detector"),
    "dima806_ai": lambda: HFImageAdapter("dima806/ai_vs_human_generated_image_detection"),
    "organika": lambda: HFImageAdapter("Organika/sdxl-detector"),
}

_face_detector: FaceDetector | None = None


def face_detector() -> FaceDetector:
    global _face_detector
    if _face_detector is None:
        _face_detector = FaceDetector(HERE.parent / "backend" / "models", "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx")
    return _face_detector


def bench_faces(models: list[str], limit: int | None) -> None:
    """Celeb-DF v2 frames. The dataset ships pre-cropped 224px faces, so they are used as-is."""
    items = load_manifest("celebdf", limit)
    crops, ys = [], []
    for it in items:
        crops.append(Image.open(DATA / it["path"]).convert("RGB"))
        ys.append(it["label"])
    print(f"celebdf: {len(crops)} images, {sum(ys)} fake")
    for key in models:
        adapter = FACE_MODELS[key]()
        t0 = time.perf_counter()
        ss = adapter(crops)
        ms = (time.perf_counter() - t0) * 1000 / len(crops)
        row = {"model": adapter.name, "dataset": "celebdf-frames", "ms_per_item": round(ms), **metrics(ys, ss)}
        save("faces", [row])
        del adapter
        torch.cuda.empty_cache()


def video_face_crops(path: Path, n_frames: int = 16) -> list[Image.Image]:
    info = probe(path)
    frames = sample_video_frames(path, n_frames, info.duration)
    fd = face_detector()
    crops = []
    for _, rgb in frames:
        faces = fd.detect(rgb, max_faces=1)
        if faces:
            crops.append(fd.crop(rgb, faces[0]))
    return crops


def bench_ffpp(models: list[str], limit: int | None) -> None:
    items = load_manifest("ffpp", limit)
    videos = []
    for it in items:
        crops = video_face_crops(DATA / it["path"])
        videos.append((crops, it["label"], it.get("method", "")))
    print(f"ffpp: {len(videos)} videos; no-face videos: {sum(1 for v in videos if not v[0])}")
    for key in models:
        adapter = FACE_MODELS[key]()
        ys, ss, methods = [], [], []
        t0 = time.perf_counter()
        for crops, y, m in videos:
            probs = adapter(crops) if crops else [0.5]
            ss.append(float(np.mean(probs)))  # GenD protocol: mean of frame probabilities
            ys.append(y)
            methods.append(m)
        ms = (time.perf_counter() - t0) * 1000 / len(videos)
        per_method = {}
        real_s = [s for s, m in zip(ss, methods) if m == "original"]
        for meth in sorted(set(methods) - {"original"}):
            fake_s = [s for s, m in zip(ss, methods) if m == meth]
            per_method[meth] = round(float(roc_auc_score([0] * len(real_s) + [1] * len(fake_s), real_s + fake_s)), 4)
        row = {"model": adapter.name, "dataset": "ffpp-c23-test", "ms_per_item": round(ms), **metrics(ys, ss), "auc_per_method": per_method}
        print("  per-method AUC:", per_method)
        save("ffpp", [row])
        del adapter
        torch.cuda.empty_cache()


def bench_aigen(models: list[str], limit: int | None) -> None:
    items = load_manifest("aigen", limit)
    videos = []
    for it in items:
        p = DATA / it["path"]
        try:
            info = probe(p)
            frames = [Image.fromarray(f) for _, f in sample_video_frames(p, 8, info.duration)]
            videos.append((frames, it["label"], it.get("source", "")))
        except Exception as exc:  # noqa: BLE001
            print("skip", p.name, exc)
    print(f"aigen: {len(videos)} videos, {sum(v[1] for v in videos)} AI-generated")
    for key in models:
        adapter = FRAME_MODELS[key]()
        ys, ss, srcs = [], [], []
        t0 = time.perf_counter()
        for frames, y, src in videos:
            ss.append(float(np.mean(adapter(frames))))
            ys.append(y)
            srcs.append(src)
        ms = (time.perf_counter() - t0) * 1000 / len(videos)
        per_source = {src: round(float(np.mean([s for s, x in zip(ss, srcs) if x == src])), 4) for src in sorted(set(srcs))}
        row = {"model": adapter.name, "dataset": "aigen-video", "ms_per_item": round(ms), **metrics(ys, ss), "mean_score_per_source": per_source}
        print("  mean score per source:", per_source)
        save("aigen", [row])
        del adapter
        torch.cuda.empty_cache()


def bench_system(_models: list[str], limit: int | None) -> None:
    """Run the *actual app pipeline* (detectors + fusion) end to end and store per-signal scores."""
    import os

    os.environ["PRELOAD_MODELS"] = "false"
    from app import pipeline
    from app.detectors.registry import registry

    registry.load()
    for m in [registry.face_model, registry.frame_model, *registry.audio_models]:
        if m is None:
            continue
        if hasattr(m, "to"):
            m.to(DEVICE)
        else:
            m.model.to(DEVICE)
    noop = lambda *_: None  # noqa: E731
    items: dict[str, dict] = {}
    video_sets = [("ffpp", load_manifest("ffpp", limit)), ("aigen", load_manifest("aigen", limit))]
    audio_sets = [("df24", load_manifest("df24", limit)), ("asv19", load_manifest("asv19", limit))]
    if os.environ.get("REUSE_AUDIO") and (RESULTS / "system_items.json").exists():
        items = {k: v for k, v in json.loads((RESULTS / "system_items.json").read_text()).items() if v["kind"] == "audio"}
        audio_sets = []
    for dname, manifest in video_sets + audio_sets:
        kind = "video" if dname in {"ffpp", "aigen"} else "audio"
        t0 = time.perf_counter()
        for it in manifest:
            path = DATA / it["path"]
            key = f"{kind}:{it['path']}"
            try:
                info = probe(path)
                fn = pipeline.analyze_video if kind == "video" else pipeline.analyze_audio
                res, _ = fn(path, info, noop)
                sig = {s["key"]: s.get("raw", s["score"]) for s in res["signals"]}  # raw detector outputs
                entry = items.setdefault(key, {"kind": kind, "label": it["label"], "source": it.get("method") or it.get("source") or dname, "sets": []})
                entry.update({"score": res["score"], "verdict": res["verdict"], "confidence": res["confidence"], "signals": sig})
                entry["sets"].append(dname)
            except Exception as exc:  # noqa: BLE001
                print("  fail", it["path"], type(exc).__name__, exc)
        print(f"{dname}: {len(manifest)} items in {time.perf_counter() - t0:.0f}s")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "system_items.json").write_text(json.dumps(items, indent=1))
    report_system(items)


def report_system(items: dict) -> None:
    from app.pipeline import FRAME_ONLY_MAX, calibrate_audio, fuse_signals

    rows = []
    groups = {
        "video: FF++ (face swaps vs real)": [v for v in items.values() if "ffpp" in v["sets"]],
        "video: AI-generated vs real": [v for v in items.values() if "aigen" in v["sets"]],
        "video: all": [v for v in items.values() if v["kind"] == "video"],
        "audio: Deepfake-Eval-2024": [v for v in items.values() if "df24" in v["sets"]],
        "audio: ASVspoof2019": [v for v in items.values() if "asv19" in v["sets"]],
    }
    for name, vs in groups.items():
        if not vs:
            continue
        ys = [v["label"] for v in vs]
        def final(v):
            if v["kind"] == "audio":
                return calibrate_audio(v["signals"]["audio"])
            sc = fuse_signals(v["signals"])[0]
            if {k for k, x in v["signals"].items() if x is not None} == {"frame"}:
                sc = min(sc, FRAME_ONLY_MAX)
            return sc

        ss = [final(v) for v in vs]
        m = metrics(ys, ss)
        fake_flag = [s >= 0.65 for s in ss]
        real_flag = [s < 0.35 for s in ss]
        m["fake_flagged"] = round(sum(f for f, y in zip(fake_flag, ys) if y) / max(1, sum(ys)), 4)
        m["real_cleared"] = round(sum(r for r, y in zip(real_flag, ys) if not y) / max(1, len(ys) - sum(ys)), 4)
        m["real_false_alarm"] = round(sum(f for f, y in zip(fake_flag, ys) if not y) / max(1, len(ys) - sum(ys)), 4)
        m["inconclusive"] = round(sum(0.35 <= s < 0.65 for s in ss) / len(ss), 4)
        rows.append({"model": "TrueSight pipeline", "dataset": name, **m})
        print(f"{name:36} n={m['n']:3} AUC {m['auc']:.3f} EER {m['eer']:.3f} Acc {m['acc@0.5']:.3f} F1 {m['f1@0.5']:.3f} | "
              f"fakes flagged {m['fake_flagged']:.0%} real cleared {m['real_cleared']:.0%} false alarm {m['real_false_alarm']:.0%} inconclusive {m['inconclusive']:.0%}")
    (RESULTS / "system.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("suite", choices=["audio", "faces", "ffpp", "aigen", "system", "system-report"])
    ap.add_argument("--models", default="")
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    if args.suite == "system-report":
        report_system(json.loads((RESULTS / "system_items.json").read_text()))
        sys.exit(0)
    table = {"audio": AUDIO_MODELS, "faces": FACE_MODELS, "ffpp": FACE_MODELS, "aigen": FRAME_MODELS, "system": {}}[args.suite]
    chosen = [m for m in args.models.split(",") if m] or list(table)
    print("device:", DEVICE, "| models:", chosen)
    {"audio": bench_audio, "faces": bench_faces, "ffpp": bench_ffpp, "aigen": bench_aigen, "system": bench_system}[args.suite](chosen, args.limit)
