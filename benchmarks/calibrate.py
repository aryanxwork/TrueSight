"""Learn the fusion/calibration layer from system_items.json with honest out-of-fold evaluation.

Audio : 1-D Platt recalibration of the voice score, fit on Deepfake-Eval-2024 (has real AND fake speech).
Video : logistic fusion  z = b + c_face*logit(face) + c_frame*logit(frame) + [a*logit(audio) + b_a]
        - missing signals contribute 0 (neutral) — NO presence indicators, because in the benchmark only the
          AI-generated clips carry soundtracks, so "has audio" would be a spurious shortcut;
        - the audio term is fixed from the audio calibration (an offset), because the video set has no real
          clips with speech to learn its false-alarm behaviour from.
Reports 5-fold out-of-fold metrics (averaged over 5 seeds) and writes final params to results/calibration.json.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

R = Path(__file__).resolve().parent / "results"
items = list(json.loads((R / "system_items.json").read_text()).values())
EPS = 1e-4
lg = lambda p: float(np.log(np.clip(p, EPS, 1 - EPS) / np.clip(1 - p, EPS, 1)))  # noqa: E731
W = {"face": 0.45, "frame": 0.30, "audio": 0.25}


def v1(s):
    a = {k: v for k, v in s.items() if v is not None}
    return 0.65 * sum(a[k] * W[k] for k in a) / sum(W[k] for k in a) + 0.35 * max(a.values())


def report(name, y, p):
    y, p = np.asarray(y), np.asarray(p)
    return {
        "rule": name, "n": int(len(y)), "auc": round(roc_auc_score(y, p), 4), "acc@0.5": round(float(((p >= 0.5) == y).mean()), 4),
        "fakes_flagged": round(float((p[y == 1] >= 0.65).mean()), 4), "fakes_missed": round(float((p[y == 1] < 0.35).mean()), 4),
        "real_false_alarm": round(float((p[y == 0] >= 0.65).mean()), 4), "real_cleared": round(float((p[y == 0] < 0.35).mean()), 4),
        "inconclusive": round(float(((p >= 0.35) & (p < 0.65)).mean()), 4),
    }


def oof(fit, predict, X, y, seeds=5):
    preds = np.zeros((seeds, len(y)))
    for s in range(seeds):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
            preds[s, te] = predict(fit(X[tr], y[tr]), X[te])
    return preds.mean(0)


# ---------------------------------------------------------------- audio calibration
df24 = [v for v in items if "df24" in v["sets"]]
asv = [v for v in items if "asv19" in v["sets"]]
ya = np.array([v["label"] for v in df24])
Xa = np.array([[lg(v["score"])] for v in df24])
fit_a = lambda X, y: LogisticRegression(C=1.0, max_iter=1000).fit(X, y)  # noqa: E731
pred_a = lambda m, X: m.predict_proba(X)[:, 1]  # noqa: E731
audio_rows = [
    report("raw voice score: DF-Eval-2024", ya, [v["score"] for v in df24]),
    report("Platt-recalibrated: DF-Eval-2024 (out-of-fold)", ya, oof(fit_a, pred_a, Xa, ya)),
]
cal_a = fit_a(Xa, ya)
A, B = float(cal_a.coef_[0][0]), float(cal_a.intercept_[0])
ys = np.array([v["label"] for v in asv])
audio_rows += [
    report("raw voice score: ASVspoof2019", ys, [v["score"] for v in asv]),
    report("Platt-recalibrated: ASVspoof2019 (never used for fitting)", ys, pred_a(cal_a, np.array([[lg(v["score"])] for v in asv]))),
]

# ---------------------------------------------------------------- video fusion
vid = [v for v in items if v["kind"] == "video"]
yv = np.array([v["label"] for v in vid])


def feats(s):
    face = lg(s["face"]) if s.get("face") is not None else 0.0
    frame = lg(s["frame"]) if s.get("frame") is not None else 0.0
    off = A * lg(s["audio"]) + B if s.get("audio") is not None else 0.0
    return [face, frame, off]


Xv = np.array([feats(v["signals"]) for v in vid])


def fit_v(X, y, l2=0.5):
    def loss(w):
        z = w[0] + X[:, 0] * w[1] + X[:, 1] * w[2] + X[:, 2]
        return np.sum(np.logaddexp(0, z) - y * z) + l2 * (w[1] ** 2 + w[2] ** 2)
    return minimize(loss, np.zeros(3), method="L-BFGS-B").x


def pred_v(w, X):
    return 1 / (1 + np.exp(-(w[0] + X[:, 0] * w[1] + X[:, 1] * w[2] + X[:, 2])))


p_v = oof(fit_v, pred_v, Xv, yv)
video_rows = [report("v1 hand-set blend", yv, [v1(v["signals"]) for v in vid]), report("calibrated fusion (out-of-fold)", yv, p_v)]
for subset in ("ffpp", "aigen"):
    idx = [i for i, v in enumerate(vid) if subset in v["sets"]]
    video_rows.append(report(f"  - v1, {subset}", yv[idx], [v1(vid[i]["signals"]) for i in idx]))
    video_rows.append(report(f"  - calibrated, {subset} (out-of-fold)", yv[idx], p_v[idx]))
w = fit_v(Xv, yv)
# The fitted intercept absorbs this benchmark's class balance; remove it so a clip with
# all-neutral signals scores 50% in production (no assumed prior).
prior_shift = float(np.log(yv.mean() / (1 - yv.mean())))
params = {
    "video": {"intercept": round(float(w[0]) - prior_shift, 4), "face": round(float(w[1]), 4), "frame": round(float(w[2]), 4),
              "fitted_intercept": round(float(w[0]), 4), "benchmark_prior_logodds": round(prior_shift, 4)},
    "audio": {"a": round(A, 4), "b": round(B, 4)},
}
(R / "calibration.json").write_text(json.dumps({"video": video_rows, "audio": audio_rows, "params": params}, indent=1))
for kind, rows in (("video", video_rows), ("audio", audio_rows)):
    print(f"\n== {kind}")
    for r in rows:
        print(f"  {r['rule']:55} n={r['n']:3} AUC {r['auc']:.3f} acc {r['acc@0.5']:.3f} | fakes flagged {r['fakes_flagged']:4.0%} missed {r['fakes_missed']:4.0%} | "
              f"real false-alarm {r['real_false_alarm']:4.0%} cleared {r['real_cleared']:4.0%} | inconclusive {r['inconclusive']:4.0%}")
print("\nparams:", json.dumps(params))
