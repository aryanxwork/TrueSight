"""Download balanced evaluation subsets used to benchmark candidate detectors.

Sources (all public on Hugging Face; used locally for evaluation only, never redistributed):
  * Deepfake-Eval-2024 (audio, official TEST protocol)  - real social-media deepfakes from 2024
  * ASVspoof 2019 LA (eval)                              - classic TTS/VC spoofing benchmark
  * Celeb-DF v2 (face frames, test split)                - cross-dataset face-swap benchmark
  * FaceForensics++ c23 (official TEST split videos)     - 5 manipulation methods + originals
"""
from __future__ import annotations

import csv
import io
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

random.seed(1234)
DATA = Path(__file__).resolve().parent / "data"
api = HfApi()


def df_eval_2024(n_per_class: int = 125) -> None:
    out = DATA / "df24"
    out.mkdir(parents=True, exist_ok=True)
    labels: dict[str, list[str]] = defaultdict(list)
    with open(DATA / "df24_test_protocol.csv", newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            base = row["Filename"].rsplit("_", 1)[0]
            labels[base].append(row["Ground Truth"].strip().lower())
    files = {}
    for info in api.list_repo_tree("xxuan-speech/Deepfake-Eval-2024-audio", "audio-data/audio-data", repo_type="dataset"):
        name = info.path.rsplit("/", 1)[-1]
        base = name.rsplit(".", 1)[0]
        if base in labels and getattr(info, "size", 0) and info.size < 4_000_000:
            files[base] = info
    pools = defaultdict(list)
    for base, info in files.items():
        lab = Counter(labels[base]).most_common(1)[0][0]
        if len(set(labels[base])) == 1 and lab in {"real", "fake"}:
            pools[lab].append(info)
    print("DF-Eval-2024 test files available:", {k: len(v) for k, v in pools.items()})
    manifest = []
    for lab, pool in pools.items():
        for info in random.sample(pool, min(n_per_class, len(pool))):
            p = hf_hub_download("xxuan-speech/Deepfake-Eval-2024-audio", info.path, repo_type="dataset", local_dir=out)
            manifest.append({"path": str(Path(p).relative_to(DATA)), "label": int(lab == "fake")})
    (DATA / "df24_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("DF-Eval-2024 sampled:", Counter(m["label"] for m in manifest))


def asvspoof2019(n_per_class: int = 150) -> None:
    import pyarrow.parquet as pq
    import soundfile as sf

    out = DATA / "asv19"
    out.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download("SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA", "data/test-00000-of-00009.parquet", repo_type="dataset")
    table = pq.read_table(p, columns=["path", "audio", "label"]).to_pylist()
    by = defaultdict(list)
    for r in table:
        by[r["label"]].append(r)
    manifest = []
    for lab, rows in by.items():
        for r in random.sample(rows, min(n_per_class, len(rows))):
            name = Path(r["path"]).stem + ".wav"
            audio = r["audio"]
            raw = audio.get("bytes")
            dest = out / name
            if raw:
                data, sr = sf.read(io.BytesIO(raw), dtype="float32")
                sf.write(dest, data, sr)
            manifest.append({"path": str(dest.relative_to(DATA)), "label": int(lab == 1)})  # 1 = spoof
    (DATA / "asv19_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("ASVspoof2019 sampled:", Counter(m["label"] for m in manifest))


def celebdf(n_per_class: int = 250) -> None:
    import pyarrow.parquet as pq

    out = DATA / "celebdf"
    out.mkdir(parents=True, exist_ok=True)
    p = hf_hub_download("thenewsupercell/celeb-df-image-dataset", "data/test-00000-of-00001.parquet", repo_type="dataset")
    rows = pq.read_table(p).to_pylist()
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["label"]].append((i, r))  # 0 = Fake, 1 = Real
    manifest = []
    for lab, items in by.items():
        for i, r in random.sample(items, min(n_per_class, len(items))):
            dest = out / f"{i:06d}.png"
            dest.write_bytes(r["image"]["bytes"])
            manifest.append({"path": str(dest.relative_to(DATA)), "label": int(lab == 0)})
    (DATA / "celebdf_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("Celeb-DF sampled:", Counter(m["label"] for m in manifest))


def ffpp(n_real: int = 40, n_fake_per_method: int = 8) -> None:
    out = DATA / "ffpp"
    pairs = json.loads((DATA / "ffpp_test.json").read_text())
    root = "faceforensics_c23/FaceForensics++_C23"
    ids = sorted({x for p in pairs for x in p})
    manifest = []
    for vid in random.sample(ids, n_real):
        p = hf_hub_download("gonnerthetooner/FaceForensics", f"{root}/original/{vid}.mp4", repo_type="dataset", local_dir=out)
        manifest.append({"path": str(Path(p).relative_to(DATA)), "label": 0, "method": "original"})
    for method in ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures", "FaceShifter"]:
        for a, b in random.sample(pairs, n_fake_per_method):
            try:
                p = hf_hub_download("gonnerthetooner/FaceForensics", f"{root}/{method}/{a}_{b}.mp4", repo_type="dataset", local_dir=out)
            except Exception as exc:  # noqa: BLE001
                print("skip", method, a, b, exc)
                continue
            manifest.append({"path": str(Path(p).relative_to(DATA)), "label": 1, "method": method})
    (DATA / "ffpp_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("FF++ sampled:", Counter(m["method"] for m in manifest))


def aigen(n_per_generator: int = 15, n_pexels: int = 30, n_ffpp_real: int = 30) -> None:
    """Fully AI-generated videos (Veo 3, Sora 2, Kling, Wan 2) vs real footage (Pexels stock + FF++ originals)."""
    import tarfile
    import zipfile

    from huggingface_hub import HfFileSystem

    fs = HfFileSystem()
    out = DATA / "aigen"
    out.mkdir(parents=True, exist_ok=True)
    manifest = []
    for gen in ["veo3", "sora2", "kling", "wan2"]:
        with fs.open(f"datasets/34data/gen-videos-{gen}/data_001.zip", "rb", block_size=1 << 20) as fh:
            zf = zipfile.ZipFile(fh)
            vids = [m for m in zf.infolist() if m.filename.lower().endswith(".mp4") and m.file_size < 8_000_000]
            for m in random.sample(vids, min(n_per_generator, len(vids))):
                dest = out / f"{gen}_{Path(m.filename).name}"
                dest.write_bytes(zf.read(m))
                manifest.append({"path": str(dest.relative_to(DATA)), "label": 1, "source": gen})
        print("got", gen)
    got = 0
    with fs.open("datasets/zengxianyu/open-sora-pexels-subset/videos/5000_0_shard_0000.tar", "rb", block_size=1 << 20) as fh:
        with tarfile.open(fileobj=fh, mode="r|") as tf:
            for member in tf:
                if got >= n_pexels:
                    break
                if member.isfile() and member.name.lower().endswith(".mp4") and member.size < 15_000_000:
                    dest = out / f"pexels_{Path(member.name).name}"
                    dest.write_bytes(tf.extractfile(member).read())
                    manifest.append({"path": str(dest.relative_to(DATA)), "label": 0, "source": "pexels"})
                    got += 1
    ff = [m for m in json.loads((DATA / "ffpp_manifest.json").read_text()) if m["label"] == 0][:n_ffpp_real]
    manifest += [{"path": m["path"], "label": 0, "source": "ffpp-original"} for m in ff]
    (DATA / "aigen_manifest.json").write_text(json.dumps(manifest, indent=1))
    print("AI-gen sampled:", Counter(m["source"] for m in manifest))


if __name__ == "__main__":
    which = sys.argv[1:] or ["df24", "asv19", "celebdf", "ffpp", "aigen"]
    for name in which:
        {"df24": df_eval_2024, "asv19": asvspoof2019, "celebdf": celebdf, "ffpp": ffpp, "aigen": aigen}[name]()
