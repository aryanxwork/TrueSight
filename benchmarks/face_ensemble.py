"""Compare the two GenD checkpoints and their average on Celeb-DF (cross-dataset) and FF++ test videos."""
import json
import sys

import numpy as np
from PIL import Image

sys.argv = [sys.argv[0]]
from bench import DATA, RESULTS, GenDAdapter, load_manifest, metrics, video_face_crops  # noqa: E402

models = {"official": GenDAdapter("yermandy/GenD_CLIP_L_14"), "hoopit": GenDAdapter("HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF")}
out = {}

celeb = load_manifest("celebdf")
imgs = [Image.open(DATA / it["path"]).convert("RGB") for it in celeb]
ys = [it["label"] for it in celeb]
sc = {k: m(imgs) for k, m in models.items()}
sc["average"] = list((np.array(sc["official"]) + np.array(sc["hoopit"])) / 2)
out["celebdf-frames"] = {k: metrics(ys, v) for k, v in sc.items()}

ff = load_manifest("ffpp")
vids = [(video_face_crops(DATA / it["path"]), it["label"]) for it in ff]
ys = [y for _, y in vids]
sv = {k: [float(np.mean(m(c))) for c, _ in vids] for k, m in models.items()}
sv["average"] = list((np.array(sv["official"]) + np.array(sv["hoopit"])) / 2)
out["ffpp-c23-test"] = {k: metrics(ys, v) for k, v in sv.items()}

(RESULTS / "face_ensemble.json").write_text(json.dumps(out, indent=1))
for ds, rows in out.items():
    for k, m in rows.items():
        print(f"{ds:15} {k:9} AUC {m['auc']:.3f} EER {m['eer']:.3f} Acc {m['acc@0.5']:.3f} BAcc {m['bal_acc@0.5']:.3f} F1 {m['f1@0.5']:.3f} Prec {m['precision@0.5']:.3f} Rec {m['recall@0.5']:.3f}")
