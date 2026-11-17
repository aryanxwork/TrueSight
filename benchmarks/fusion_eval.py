"""Compare fusion rules on per-signal scores saved by `bench.py system` (results/system_items.json)."""
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

R = Path(__file__).resolve().parent / "results"
items = [v for v in json.loads((R / "system_items.json").read_text()).values() if v["kind"] == "video"]
REL = {"face": 0.95, "frame": 0.7, "audio": 0.9}
W = {"face": 0.45, "frame": 0.30, "audio": 0.25}


def act(s):
    return {k: v for k, v in s.items() if v is not None}


RULES = {
    "mean/peak blend (v1)": lambda s: (lambda a: 0.65 * sum(a[k] * W[k] for k in a) / sum(W[k] for k in a) + 0.35 * max(a.values()))(act(s)),
    "weighted mean": lambda s: (lambda a: sum(a[k] * W[k] for k in a) / sum(W[k] for k in a))(act(s)),
    "max": lambda s: max(act(s).values()),
    "noisy-OR (reliability)": lambda s: 1 - np.prod([1 - REL[k] * v for k, v in act(s).items()]),
    "max (reliability)": lambda s: max(REL[k] * v for k, v in act(s).items()),
}


def evaluate(vs, name):
    y = np.array([v["label"] for v in vs])
    print(f"\n== {name} (n={len(vs)}, fake={y.sum()})")
    for rule, fn in RULES.items():
        s = np.array([fn(v["signals"]) for v in vs])
        auc = roc_auc_score(y, s)
        flagged = (s[y == 1] >= 0.65).mean()
        missed = (s[y == 1] < 0.35).mean()
        fa = (s[y == 0] >= 0.65).mean()
        cleared = (s[y == 0] < 0.35).mean()
        acc = ((s >= 0.5) == y).mean()
        print(f"  {rule:24} AUC {auc:.3f} acc@0.5 {acc:.3f} | fakes flagged {flagged:4.0%} missed {missed:4.0%} | real false-alarm {fa:4.0%} cleared {cleared:4.0%}")


sources = sorted({v["source"] for v in items})
evaluate([v for v in items if "ffpp" in v["sets"]], "FF++ face manipulation")
evaluate([v for v in items if "aigen" in v["sets"]], "AI-generated video vs real")
evaluate(items, "All video")
print("\nPer-source mean signals:")
for src in sources:
    vs = [v for v in items if v["source"] == src]
    means = {k: np.mean([v["signals"][k] for v in vs if v["signals"].get(k) is not None]) if any(v["signals"].get(k) is not None for v in vs) else None for k in ("face", "frame", "audio")}
    cover = {k: sum(v["signals"].get(k) is not None for v in vs) for k in ("face", "frame", "audio")}
    print(f"  {src:15} n={len(vs):3} " + "  ".join(f"{k}={means[k]:.2f}({cover[k]})" if means[k] is not None else f"{k}=—" for k in means))
