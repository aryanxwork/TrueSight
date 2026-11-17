"""Generate report figures from the saved benchmark results (benchmarks/results/*.json)."""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
from sklearn.metrics import roc_curve  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "benchmarks" / "results"
OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(ROOT / "backend"))

plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.8,
    "axes.edgecolor": "#444", "axes.labelcolor": "#222", "xtick.color": "#333", "ytick.color": "#333",
    "axes.grid": True, "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})
# Fixed categorical order (never cycled): dark, accent, then neutrals.
C = ["#1f3a5f", "#7aa516", "#c0504d", "#8064a2", "#4bacc6", "#9b9b9b"]


def short(m):
    return {
        "wasitaigeneratedcom/ai-voice-detector-small": "tropa-voice-mini",
        "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification": "Gustking XLS-R",
        "garystafford/wav2vec2-deepfake-voice-detector": "garystafford wav2vec2",
        "mo-thecreator/Deepfake-audio-detection": "mo-thecreator wav2vec2",
        "MelodyMachine/Deepfake-audio-detection-V2": "MelodyMachine V2",
    }.get(m, m)


# 1) ROC curves: audio models on Deepfake-Eval-2024
rows = [r for r in json.loads((RES / "audio.json").read_text()) if r["dataset"] == "df24"]
rows.sort(key=lambda r: -r["auc"])
fig, ax = plt.subplots(figsize=(5.2, 4.0))
for i, r in enumerate(rows):
    fpr, tpr, _ = roc_curve(r["labels"], r["scores"])
    ax.plot(fpr, tpr, lw=2 if i == 0 else 1.3, color=C[i], label=f"{short(r['model'])} (AUC {r['auc']:.3f})")
ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#999")
ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
ax.legend(loc="lower right", fontsize=8.5)
fig.savefig(OUT / "roc_audio_df24.png")
plt.close(fig)

# 2) Face models: FF++ vs Celeb-DF AUC
ff = {r["model"]: r["auc"] for r in json.loads((RES / "ffpp.json").read_text())}
cd = {r["model"]: r["auc"] for r in json.loads((RES / "faces.json").read_text())}
names = {
    "HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF": "GenD (HoopitAI)",
    "yermandy/GenD_CLIP_L_14": "GenD (official)",
    "buildborderless/CommunityForensics-DeepfakeDet-ViT": "CommunityForensics",
    "prithivMLmods/deepfake-detector-model-v1": "prithiv SigLIP v1",
    "Wvolf/ViT_Deepfake_Detection": "Wvolf ViT",
    "prithivMLmods/Deep-Fake-Detector-v2-Model": "prithiv ViT v2",
    "dima806/deepfake_vs_real_image_detection": "dima806 ViT",
}
order = sorted(names, key=lambda m: -cd.get(m, 0))
y = np.arange(len(order))
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.barh(y - 0.19, [ff[m] for m in order], height=0.36, color=C[0], label="FaceForensics++ c23 test")
ax.barh(y + 0.19, [cd[m] for m in order], height=0.36, color=C[1], label="Celeb-DF v2 (cross-dataset)")
ax.axvline(0.5, color="#c0504d", lw=0.9, ls="--")
ax.text(0.505, len(order) - 0.45, "chance", color="#c0504d", fontsize=8.5)
ax.set_yticks(y, [names[m] for m in order])
ax.invert_yaxis()
ax.set(xlim=(0.4, 1.0), xlabel="ROC-AUC")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right", fontsize=8.5)
fig.savefig(OUT / "face_models_auc.png")
plt.close(fig)

# 3) Face-size diagnosis: false-positive rate on REAL faces by face size
diag = json.loads((RES / "diag_faces.json").read_text())
real = [d for d in diag if d["label"] == 0]
buckets = [(0, 64, "<64"), (64, 96, "64-96"), (96, 128, "96-128"), (128, 192, "128-192"), (192, 99999, ">=192")]
rates, ns = [], []
for lo, hi, _ in buckets:
    b = [d["score"] for d in real if lo <= d["side"] < hi]
    rates.append(100 * np.mean(np.array(b) > 0.5))
    ns.append(len(b))
fig, ax = plt.subplots(figsize=(5.2, 3.0))
cols = [C[2] if lo < 96 else C[0] for lo, _, _ in buckets]
bars = ax.bar([b[2] for b in buckets], rates, color=cols, width=0.6)
for bar, r, n in zip(bars, rates, ns):
    ax.text(bar.get_x() + bar.get_width() / 2, r + 2, f"{r:.0f}%\n(n={n})", ha="center", fontsize=8.5)
ax.axvline(1.5, color="#555", lw=0.8, ls=":")
ax.text(1.55, 92, "gate: 96 px", fontsize=8.5, color="#333")
ax.set(ylabel="Real faces scored > 0.5 (%)", xlabel="Face size (pixels, longer side)", ylim=(0, 110))
ax.grid(axis="x", visible=False)
fig.savefig(OUT / "face_size_fp.png")
plt.close(fig)

# 4) System-level ROC (deployed fusion)
from app.pipeline import FRAME_ONLY_MAX, calibrate_audio, fuse_signals  # noqa: E402

items = json.loads((RES / "system_items.json").read_text())


def final(v):
    if v["kind"] == "audio":
        return calibrate_audio(v["signals"]["audio"])
    s = fuse_signals(v["signals"])[0]
    if {k for k, x in v["signals"].items() if x is not None} == {"frame"}:
        s = min(s, FRAME_ONLY_MAX)
    return s


groups = [
    ("Video: FaceForensics++", lambda v: "ffpp" in v["sets"]),
    ("Video: AI-generated vs real", lambda v: "aigen" in v["sets"]),
    ("Audio: Deepfake-Eval-2024", lambda v: "df24" in v["sets"]),
    ("Audio: ASVspoof 2019", lambda v: "asv19" in v["sets"]),
]
from sklearn.metrics import roc_auc_score  # noqa: E402

fig, ax = plt.subplots(figsize=(5.2, 4.0))
for i, (name, f) in enumerate(groups):
    vs = [v for v in items.values() if f(v)]
    yv = [v["label"] for v in vs]
    sv = [final(v) for v in vs]
    fpr, tpr, _ = roc_curve(yv, sv)
    ax.plot(fpr, tpr, lw=1.6, color=C[i], label=f"{name} (AUC {roc_auc_score(yv, sv):.3f})")
ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#999")
ax.set(xlabel="False positive rate", ylabel="True positive rate", xlim=(0, 1), ylim=(0, 1.01))
ax.legend(loc="lower right", fontsize=8.5)
fig.savefig(OUT / "roc_system.png")
plt.close(fig)

# 5) Architecture diagram
fig, ax = plt.subplots(figsize=(7.2, 4.3))
ax.set_xlim(0, 100)
ax.set_ylim(0, 62)
ax.axis("off")


def box(x, y, w, h, text, fc="#ffffff", ec="#1f3a5f", fs=8.6, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.2", fc=fc, ec=ec, lw=1.0))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, weight="bold" if bold else "normal", wrap=True)


def arrow(x1, y1, x2, y2):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9, lw=0.9, color="#333"))


box(1, 26, 13, 10, "Browser\n(React UI)", fc="#f2f7e6", ec="#7aa516", bold=True)
box(18, 26, 15, 10, "FastAPI\nvalidation +\njob queue", fc="#eef2f8")
arrow(14.6, 31, 17.4, 31)
box(37, 44, 17, 11, "Frame sampling\n(16 frames)\n+ YuNet faces", fc="#ffffff")
box(37, 26, 17, 11, "Audio decode\n16 kHz mono,\nsilence trim", fc="#ffffff")
arrow(33.6, 33, 36.4, 47)
arrow(33.6, 31, 36.4, 31)
box(58, 50, 19, 8, "GenD CLIP-L\nface forgery", fc="#fff7f0", ec="#c0504d")
box(58, 38.5, 19, 8, "CF-ViT + dima806\nAI-generated frames", fc="#fff7f0", ec="#c0504d")
box(58, 26, 19, 9, "tropa-voice-mini\nsynthetic voice", fc="#fff7f0", ec="#c0504d")
arrow(54.6, 51, 57.4, 54)
arrow(54.6, 48, 57.4, 42.5)
arrow(54.6, 31, 57.4, 30.5)
box(81, 33, 17, 18, "Calibrated\nlogistic fusion\n+ verdict bands", fc="#eef2f8", bold=True)
arrow(77.6, 54, 80.6, 46)
arrow(77.6, 42.5, 80.6, 42)
arrow(77.6, 30.5, 80.6, 37)
box(37, 6, 17, 9, "MongoDB Atlas\n(results only,\n30-day TTL)", fc="#f2f7e6", ec="#7aa516")
box(58, 6, 19, 9, "Result JSON:\nscore, signals,\ntimeline, evidence", fc="#ffffff")
arrow(89.5, 32.4, 77.6, 13)
arrow(57.4, 10.5, 54.6, 10.5)
arrow(37, 10.5, 9, 25.4)
ax.text(15, 8, "browser polls\nGET /api/analyses/{id}", fontsize=8.2, color="#555", style="italic", ha="center")
fig.savefig(OUT / "architecture.png")
plt.close(fig)
print("figures written to", OUT)
