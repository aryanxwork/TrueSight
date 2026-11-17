"""AI-generated-video signal: compare single detectors vs a calibrated 2-model ensemble.

Calibration (logistic regression on logits) is evaluated with 5-fold stratified CV,
grouped so every clip's frames stay in one fold; results are out-of-fold only.
"""
import json
import sys

import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.argv = [sys.argv[0]]
from bench import DATA, RESULTS, HFImageAdapter, load_manifest, metrics  # noqa: E402
from app.media import probe, sample_video_frames  # noqa: E402

items = load_manifest("aigen")
videos = []
for it in items:
    p = DATA / it["path"]
    info = probe(p)
    videos.append(([Image.fromarray(f) for _, f in sample_video_frames(p, 8, info.duration)], it["label"], it["source"]))

models = {
    "cf": HFImageAdapter("buildborderless/CommunityForensics-DeepfakeDet-ViT"),
    "dima": HFImageAdapter("dima806/ai_vs_human_generated_image_detection"),
}
eps = 1e-6
logit = lambda p: np.log(np.clip(p, eps, 1 - eps) / np.clip(1 - p, eps, 1))  # noqa: E731
feats = {k: np.array([float(np.mean(logit(np.array(m(frames))))) for frames, _, _ in videos]) for k, m in models.items()}
y = np.array([lab for _, lab, _ in videos])
src = [s for _, _, s in videos]

out = {}
for k in feats:
    out[k + " (raw)"] = metrics(y.tolist(), (1 / (1 + np.exp(-feats[k]))).tolist())

X_all = {"cf": feats["cf"][:, None], "dima": feats["dima"][:, None], "cf+dima": np.stack([feats["cf"], feats["dima"]], 1)}
skf = StratifiedKFold(5, shuffle=True, random_state=0)
coefs = {}
for name, X in X_all.items():
    oof = np.zeros(len(y))
    for tr, te in skf.split(X, y):
        lr = LogisticRegression(C=1.0).fit(X[tr], y[tr])
        oof[te] = lr.predict_proba(X[te])[:, 1]
    full = LogisticRegression(C=1.0).fit(X, y)
    coefs[name] = {"coef": full.coef_[0].round(4).tolist(), "intercept": round(float(full.intercept_[0]), 4)}
    m = metrics(y.tolist(), oof.tolist())
    m["mean_by_source"] = {s: round(float(np.mean([o for o, x in zip(oof, src) if x == s])), 3) for s in sorted(set(src))}
    out[name + " (calibrated, out-of-fold)"] = m

(RESULTS / "frame_ensemble.json").write_text(json.dumps({"metrics": out, "calibration": coefs, "raw_logits": {k: v.round(4).tolist() for k, v in feats.items()}, "labels": y.tolist(), "sources": src}, indent=1))
for k, m in out.items():
    print(f"{k:38} AUC {m['auc']:.3f} EER {m['eer']:.3f} Acc {m['acc@0.5']:.3f} BAcc {m['bal_acc@0.5']:.3f} F1 {m['f1@0.5']:.3f} Prec {m['precision@0.5']:.3f} Rec {m['recall@0.5']:.3f}", m.get("mean_by_source", ""))
print("calibration (fit on all):", coefs)
