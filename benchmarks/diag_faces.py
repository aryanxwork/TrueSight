"""Diagnose GenD false positives: per-face size / detector confidence / score on real vs fake videos."""
import json
import sys

import numpy as np

sys.argv = [sys.argv[0]]
from bench import DATA, GenDAdapter, face_detector, load_manifest  # noqa: E402
from app.media import probe, sample_video_frames  # noqa: E402

gend = GenDAdapter("HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF")
fd = face_detector()
rows = []
manifest = [m for m in load_manifest("aigen") if m["source"] in {"pexels", "veo3", "sora2"}] + [
    m for m in load_manifest("ffpp") if m["method"] in {"original", "Deepfakes"}
][:30]
for it in manifest:
    p = DATA / it["path"]
    info = probe(p)
    for t, rgb in sample_video_frames(p, 16, info.duration):
        for f in fd.detect(rgb, max_faces=2):
            x, y, w, h = f["box"]
            s = gend([fd.crop(rgb, f)])[0]
            rows.append({"src": it.get("source") or it.get("method"), "label": it["label"], "side": int(max(w, h)),
                         "rel": round(max(w, h) / min(rgb.shape[:2]), 3), "conf": round(f["score"], 3), "score": round(s, 3)})
json.dump(rows, open("results/diag_faces.json", "w"), indent=0)
import collections  # noqa: E402

for src in sorted({r["src"] for r in rows}):
    rs = [r for r in rows if r["src"] == src]
    print(f"{src:12} faces={len(rs):4} mean score {np.mean([r['score'] for r in rs]):.2f} | median side {np.median([r['side'] for r in rs]):.0f}px")
print("\nReal faces (pexels + original): score by face size bucket / detector confidence")
real = [r for r in rows if r["label"] == 0]
for lo, hi in [(0, 64), (64, 96), (96, 128), (128, 192), (192, 9999)]:
    b = [r["score"] for r in real if lo <= r["side"] < hi]
    if b:
        print(f"  side {lo:4}-{hi:<4}: n={len(b):4} mean {np.mean(b):.2f}  >0.5: {np.mean(np.array(b) > 0.5):.0%}")
for lo, hi in [(0, 0.8), (0.8, 0.9), (0.9, 1.01)]:
    b = [r["score"] for r in real if lo <= r["conf"] < hi]
    if b:
        print(f"  conf {lo:.1f}-{hi:.2f}: n={len(b):4} mean {np.mean(b):.2f}  >0.5: {np.mean(np.array(b) > 0.5):.0%}")
fake = [r for r in rows if r["label"] == 1 and r["src"] == "Deepfakes"]
print("\nDeepfakes faces by size:", collections.Counter(min(4, r["side"] // 64) for r in fake))
