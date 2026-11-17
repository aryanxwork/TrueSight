// Model cards shown on the site. Every number comes from our own runs: see benchmarks/REPORT.md.
export interface ModelCard {
  role: string;
  name: string;
  repo: string;
  href: string;
  blurb: string;
  metrics: { k: string; v: string }[];
}

export const BENCHMARKED_COUNT = 17;

export const MODEL_CARDS: ModelCard[] = [
  {
    role: "Face forgery",
    name: "GenD · CLIP ViT-L/14",
    repo: "HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF",
    href: "https://huggingface.co/HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF",
    blurb:
      "Built on the WACV 2026 GenD method: it fine-tunes only CLIP's LayerNorms so it generalises to face-swap methods it never saw. Faces are eye-aligned with a 1.3× crop first.",
    metrics: [
      { k: "AUC · Celeb-DF (unseen)", v: "0.953" },
      { k: "AUC · FF++ test", v: "0.982" },
    ],
  },
  {
    role: "AI-generated video",
    name: "CommunityForensics + AI-vs-Human ViT",
    repo: "buildborderless/CommunityForensics-DeepfakeDet-ViT",
    href: "https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT",
    blurb:
      "Two whole-frame detectors fused with a calibrated logistic layer to catch fully synthetic clips (Sora, Veo, Kling, Wan). The weakest signal, so it carries the least weight.",
    metrics: [
      { k: "AUC · Veo3/Sora2/Kling/Wan2", v: "0.794" },
      { k: "Accuracy (out-of-fold)", v: "73%" },
    ],
  },
  {
    role: "Synthetic voice",
    name: "tropa-voice-mini",
    repo: "wasitaigeneratedcom/ai-voice-detector-small",
    href: "https://huggingface.co/wasitaigeneratedcom/ai-voice-detector-small",
    blurb:
      "XLS-R-300M with a layer-gated attentive head, scored in 6-second windows. It beat 4 other open voice detectors by a wide margin on real-world 2024 deepfakes.",
    metrics: [
      { k: "AUC · Deepfake-Eval-2024", v: "0.928" },
      { k: "AUC · ASVspoof 2019", v: "1.000" },
    ],
  },
];
