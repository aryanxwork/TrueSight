# -*- coding: utf-8 -*-
"""Single source of truth for the TrueSight project report.

Inline markup: **bold**, *italic*, `code`, $inline math$ (LaTeX subset).
Blocks are rendered both to PDF (build_pdf.py) and to LaTeX (build_tex.py).
"""

META = {
    "course": "UML501 – Machine Learning",
    "title": "TrueSight",
    "subtitle": "A Multimodal Deepfake Detection System for Video and Audio",
    "kind": "Project Report",
    "tagline": "Benchmark-Driven Model Selection with Calibrated Signal Fusion",
    "authors": [("1024030679", "Aryan Sharma"), ("1024030687", "Maithli Arora")],
    "group": "Group: 3C5A",
    "year": "BE Third Year, CSE",
    "evaluation": "Project Evaluation",
    "dept": "Computer Science and Engineering Department",
    "inst": "Thapar Institute of Engineering and Technology, Patiala",
}

ABSTRACT = [
    "TrueSight is a web-based system that estimates the probability that an uploaded video or audio clip is a deepfake. "
    "Rather than adopting detectors on the strength of their published accuracy, every model in the system was selected by "
    "benchmarking seventeen open-source detectors on public datasets they were not trained on. This evaluation showed that most "
    "popular community models, despite reported accuracies of 92–99%, perform close to chance (ROC–AUC ≈ 0.5) outside their "
    "own training data.",
    "The final system combines three specialised detectors – a GenD CLIP ViT-L/14 face-forgery model, a calibrated ensemble of two "
    "AI-generated-image detectors, and the tropa-voice-mini synthetic-speech detector – through a logistic fusion layer whose "
    "parameters were fitted and validated with cross-validation. Benchmark-driven diagnosis also produced two safeguards: a "
    "face-size gate that removes a major source of false positives, and a cap that prevents the weakest signal from issuing a "
    "*deepfake* verdict on its own.",
    "End to end, the system reaches a ROC–AUC of **0.971** on FaceForensics++ face-swap videos, **0.899** on fully AI-generated "
    "videos (Veo 3, Sora 2, Kling, Wan 2) and **0.921** on real-world audio deepfakes from Deepfake-Eval-2024, while keeping false "
    "alarms on genuine media at 5–7%. The application comprises a React front end, a FastAPI back end with an asynchronous job "
    "queue and GPU inference, and MongoDB Atlas storage that retains analysis results only.",
]

F = "figures/"

BODY = [
    # ------------------------------------------------------------------ 1
    ("chapter", "Introduction"),
    ("section", "Background and Context"),
    ("p", "Deepfakes – synthetic or manipulated media produced with generative models – have moved from research curiosities to "
          "everyday tools. Face-swapping applications can replace a person's identity in a video, modern text-to-video generators such "
          "as Sora, Veo and Kling produce photorealistic clips from a prompt, and commercial voice-cloning services reproduce a "
          "speaker's voice from a few seconds of reference audio. These capabilities are used for fraud, impersonation of public "
          "figures and misinformation, and an ordinary viewer can no longer reliably tell genuine media from synthetic media by "
          "inspection alone."),
    ("p", "TrueSight addresses this problem directly. A user uploads a video or audio clip through a web interface, without creating "
          "an account, and receives a single calibrated probability that the clip is a deepfake, together with an explanation of which "
          "signals drove the decision and where in the clip the evidence lies. Uploaded files are deleted as soon as the analysis "
          "completes; only the analysis result is retained."),
    ("section", "Problem Statement"),
    ("p", "Given an uploaded media file $m$ (video or audio), estimate $P(\\mathrm{fake} \\mid m)$, the probability that $m$ contains "
          "synthetic or manipulated content, and communicate it as a verdict that a non-expert can act on. The estimate must:"),
    ("enum", [
        "cover the three dominant classes of synthetic media – face manipulation, fully generated video and synthetic speech;",
        "generalise to generators and datasets that were not seen during model development;",
        "keep false alarms on genuine media low, since a false accusation of fabrication is itself harmful; and",
        "run within the latency budget of an interactive web application.",
    ]),
    ("section", "Motivation: The Generalisation Gap"),
    ("p", "A large number of pre-trained deepfake detectors are publicly available, many reporting test accuracies above 95%. Such "
          "figures are almost always measured on a held-out split of the same dataset used for training, so they describe how well a "
          "model recognises the artefacts of one particular generator and data pipeline – not how it behaves on media from the wild. "
          "Recent in-the-wild benchmarks have shown that detector performance can collapse when the test distribution shifts [3]. A "
          "practical detector therefore cannot be assembled by picking the models with the best reported numbers; the numbers "
          "themselves must be re-measured under conditions that resemble deployment. This observation shaped the entire methodology "
          "of the project."),
    ("section", "Objectives"),
    ("enum", [
        "**Select models by evidence.** Benchmark a broad set of open-source detectors for each modality on public datasets they were "
        "not trained on, and choose models on measured cross-dataset performance.",
        "**Build a multimodal pipeline** that analyses the faces, whole frames and soundtrack of a video, and the voice in an audio "
        "clip, with preprocessing identical between benchmarking and deployment.",
        "**Fuse and calibrate** the detector outputs into a single probability whose verdict bands correspond to measured error rates, "
        "validated without test-set leakage.",
        "**Deliver a complete application** – a responsive web interface, a robust API with layered validation and persistent "
        "storage – that runs end to end on commodity hardware.",
    ]),
    ("section", "Scope"),
    ("p", "The system accepts video (MP4, MOV, WebM, MKV, AVI, M4V; up to 50 MB and 2 minutes) and audio (MP3, WAV, M4A, AAC, OGG, "
          "Opus, FLAC, WebM; up to 25 MB and 5 minutes). It requires no sign-in: each browser receives an anonymous identifier that "
          "scopes its own history. The system runs locally and uses a GPU where one is available. Image-only deepfakes, live streams "
          "and text are outside the scope of this project."),

    # ------------------------------------------------------------------ 2
    ("chapter", "Background"),
    ("section", "Categories of Synthetic Media"),
    ("p", "TrueSight treats deepfake detection as three related but distinct problems, each with its own artefacts and its own "
          "detector (Table 2.1)."),
    ("table", "Categories of synthetic media addressed by TrueSight.",
     ["Category", "Typical generators", "Artefacts exploited", "TrueSight signal"],
     [["Face manipulation (swap, reenactment, lip-sync)", "DeepFakes, FaceSwap, Face2Face, NeuralTextures, FaceShifter",
       "Blending boundaries; texture and identity inconsistencies in the face region", "Face forgery"],
      ["Fully generated video", "Sora 2, Veo 3, Kling, Wan 2", "Generator fingerprints across the whole frame", "AI-generated visuals"],
      ["Synthetic speech", "Text-to-speech and voice cloning", "Spectral and prosodic traces of neural vocoders", "Synthetic voice"]],
     [0.24, 0.27, 0.31, 0.18], "LLLL"),
    ("section", "Detection Approaches"),
    ("p", "Early detectors were convolutional networks trained end to end on face crops from a single benchmark such as "
          "FaceForensics++ [4]. Such models learn highly specific artefacts and are known to generalise poorly to unseen manipulation "
          "methods. A more robust family builds on large pre-trained foundation models: rather than learning visual features from "
          "scratch, the detector adapts a model such as CLIP [9], whose representation was learned from hundreds of millions of "
          "image–text pairs. **GenD** [1] is a recent example: it freezes a CLIP ViT-L/14 backbone, fine-tunes only its LayerNorm "
          "parameters (about 0.03% of the weights) and L2-normalises the features onto a hypersphere before a linear classifier, "
          "reporting state-of-the-art cross-dataset AUC."),
    ("p", "For fully generated imagery, **CommunityForensics** [2] trains a Vision Transformer [10] on 2.7 million images from 4,803 "
          "generators, on the premise that generator diversity is the key to generalisation. In speech, self-supervised models such "
          "as wav2vec 2.0 [7] and its multilingual extension XLS-R [8] provide representations that transfer well to spoofing "
          "detection when fine-tuned with a suitable classification head."),
    ("section", "Evaluation under Distribution Shift"),
    ("p", "Two evaluation practices are used throughout this report. **Cross-dataset evaluation** tests a model on a dataset it "
          "was not trained on, e.g. training on FaceForensics++ and testing on Celeb-DF [5]. **In-the-wild evaluation** uses media "
          "that actually circulated publicly: Deepfake-Eval-2024 [3] collects deepfakes shared on social media in 2024, on which "
          "open-source detectors lose much of their benchmark AUC [3, 15]. Both estimate deployed, not laboratory, performance."),

    # ------------------------------------------------------------------ 3
    ("chapter", "Methodology and System Design"),
    ("section", "System Overview"),
    ("p", "TrueSight is organised as a set of independent detectors followed by a fusion layer (Figure 3.1). An upload is validated "
          "and placed on a job queue; a worker decodes it, routes the visual and acoustic content to the appropriate detectors, fuses "
          "their outputs into one calibrated probability and stores the result, while the browser polls the job for progress. Each "
          "detector outputs the probability that its own kind of manipulation is present. A signal that cannot be computed for a "
          "given clip – for example the face signal for a video without usable faces – is marked as skipped and contributes "
          "nothing to the fused score."),
    ("figure", F + "architecture.png", "Architecture of TrueSight: validation and queuing, modality-specific detectors, calibrated "
                                       "fusion and storage.", 0.92),
    ("section", "Media Ingestion and Validation"),
    ("p", "Uploads pass through four layers of validation before any model runs:"),
    ("bullets", [
        "**Client:** extension, MIME type, file size and duration are checked in the browser before uploading.",
        "**Request:** `Content-Length`, extension and content type are checked before the request body is read.",
        "**Streaming:** the size limit is enforced while the file is written to disk.",
        "**Decoding:** the file is probed with PyAV (bundled FFmpeg). It must decode, contain the expected stream – a video "
        "track for the video section, an audio track for the audio section – and fall between the 1-second minimum and the "
        "per-type maximum duration.",
    ]),
    ("p", "A file that fails any check is rejected with a specific, user-readable message, for example *“This file has no video "
          "track. Upload it in the Audio section instead.”* Per-IP rate limiting and a bounded job queue protect the service from "
          "abuse."),
    ("section", "Video Analysis Pipeline"),
    ("subsection", "Frame Sampling"),
    ("p", "Up to $N = 16$ frames are sampled at evenly spaced timestamps $t_i = T(i + 0.5)/N$, where $T$ is the clip duration, using "
          "keyframe seeking with a sequential-decoding fallback for files whose index does not support seeking. Frames are downscaled "
          "so that their longer side does not exceed 1920 pixels."),
    ("subsection", "Face Localisation, Alignment and Gating"),
    ("p", "Faces are detected with OpenCV's YuNet detector [13], which also returns five facial landmarks. Each face is rotated so that "
          "the eyes are level and cropped to a square 1.3 times the size of its bounding box, matching the DeepfakeBench convention "
          "[12] used to train the face model. A face is analysed only if its longer side is at least 96 pixels and the detector "
          "confidence is at least 0.9; Section 5.4 shows why this gate is necessary."),
    ("subsection", "Face-Forgery Detector"),
    ("p", "Each aligned crop $x$ is scored by GenD [1], a CLIP ViT-L/14 encoder $f$ whose features are L2-normalised before a linear "
          "head $(W, c)$:"),
    ("eq", r"p_{\mathrm{face}}(x) = \mathrm{softmax}\left( W \frac{f(x)}{\|f(x)\|_2} + c \right)_{\mathrm{fake}}"),
    ("p", "The video-level face score is the mean, over frames, of the per-frame maximum across faces, following the GenD evaluation "
          "protocol. The architecture is re-implemented directly with the Transformers library rather than by executing the model "
          "repository's own code, which removes a supply-chain risk."),
    ("subsection", "AI-Generated Frame Detector"),
    ("p", "Whole frames are scored by two image detectors: CommunityForensics ViT [2] and an AI-vs-human ViT (dima806). Neither is "
          "well calibrated on video frames, so their outputs are combined by logistic regression on the mean frame logit of each "
          "model:"),
    ("eq", r"p_{\mathrm{frame}} = \sigma\left(\beta_0 + \beta_1 \bar{\ell}_{\mathrm{CF}} + \beta_2 \bar{\ell}_{\mathrm{dima}}\right), "
           r"\quad \bar{\ell}_k = \frac{1}{N}\sum_{i=1}^{N} \mathrm{logit}\, p_k(\mathrm{frame}_i)"),
    ("p", "The coefficients $(\\beta_0, \\beta_1, \\beta_2) = (3.833, 0.257, 0.691)$ were fitted on the AI-generated video benchmark and "
          "evaluated with five-fold cross-validation (Section 5.3)."),
    ("subsection", "Soundtrack"),
    ("p", "If the video contains an audio track with speech, it is analysed by the same voice detector as audio uploads (Section 3.4). "
          "Fully generated clips from Sora 2 and Veo 3 usually contain generated speech, which makes the soundtrack a strong "
          "additional signal for exactly the cases where the frame detector is weakest."),
    ("section", "Audio Analysis Pipeline"),
    ("p", "Audio is decoded to 16 kHz mono, and leading and trailing silence (windows below −50 dBFS) is trimmed. The voice detector, "
          "tropa-voice-mini [14], is an XLS-R-300M backbone [8] with a layer-gated attentive-statistics head. It scores 6-second "
          "windows with a 3-second hop; the clip logit is the mean of the top 30% of window logits, so that a short synthetic passage "
          "inside a long genuine recording still raises the score. The model's published calibration is refined with a second Platt "
          "layer [11] fitted on Deepfake-Eval-2024:"),
    ("eq", r"p_{\mathrm{audio}} = \sigma\left(a \cdot \mathrm{logit}\, p_{\mathrm{raw}} + b\right), \quad a = 0.549,\ b = -0.569"),
    ("p", "Per-window scores pass through the same calibration and form the timeline shown to the user."),
    ("section", "Calibrated Signal Fusion"),
    ("p", "For a video, the three signals are combined by a logistic model on their logits:"),
    ("eq", r"z = \beta_0 + \beta_{\mathrm{face}}\, \mathrm{logit}\, p_{\mathrm{face}} + \beta_{\mathrm{frame}}\, \mathrm{logit}\, "
           r"p_{\mathrm{frame}} + \mathrm{logit}\, p_{\mathrm{audio}}, \qquad P(\mathrm{fake}) = \sigma(z)"),
    ("p", "A missing signal contributes zero, so it is neutral. The audio term enters with unit weight because $p_{audio}$ is already "
          "calibrated on real-world data that contains genuine speech; the video benchmark has no genuine clips with speech and "
          "therefore cannot learn the false-alarm behaviour of the audio term (Section 5.5). The fitted weights are "
          "$\\beta_{face} = 1.597$ and $\\beta_{frame} = 0.935$. The fitted intercept was shifted by the benchmark's log-odds of the "
          "fake class, so that the deployed model does not assume most uploads are fake: $\\beta_0 = 0.532 − 0.326 = 0.206$."),
    ("p", "Three further rules complete the decision layer:"),
    ("bullets", [
        "**Frame-only cap.** If the AI-generation check is the only signal available, $P(\\mathrm{fake})$ is capped at 0.64, so the "
        "weakest detector can never by itself produce a *likely deepfake* verdict.",
        "**Verdict bands.** $P < 0.35$ is reported as *likely authentic*, $0.35 \\le P < 0.65$ as *inconclusive* and $P \\ge 0.65$ as "
        "*likely deepfake*.",
        "**Confidence.** A low, medium or high confidence level combines the distance of $P$ from 0.5 with the agreement between "
        "signals, defined as the share of total evidence $|\\beta_k\\, \\mathrm{logit}\\, p_k|$ that points the same way as the final "
        "decision.",
    ]),
    ("section", "Application Architecture"),
    ("p", "**Back end.** A FastAPI service exposes `POST /api/analyze/{video|audio}`, which validates the upload and returns "
          "`202 Accepted` with a job identifier, and `GET /api/analyses/{id}`, which returns the job's status, stage, progress and, "
          "on completion, the result. Inference runs on a single worker thread so that the GPU is never contended, while the "
          "asynchronous event loop keeps serving requests. Models are loaded once at start-up, moved to the GPU when one is available "
          "and can be loaded fully offline from a local cache."),
    ("p", "**Storage.** Results are stored in a MongoDB Atlas collection with indexes on `(clientId, createdAt)` and `status`, and a "
          "TTL index that deletes each result 30 days after creation. Uploaded media and face thumbnails are never written to the "
          "database. If the database is unreachable, the service falls back to in-memory storage and continues to accept uploads."),
    ("p", "**Front end.** A React 19 and TypeScript single-page application provides two vertically separated upload panels – one for "
          "video and one for audio – with drag-and-drop, client-side validation, previews (including a waveform for audio), upload "
          "and analysis progress, and an animated result view: a probability gauge, per-signal bars, a score timeline with hover "
          "inspection, and thumbnails of the most suspicious faces or frames. A history view lists the browser's own previous scans."),
    ("section", "Technology Stack"),
    ("table", "Technology stack.",
     ["Layer", "Technology"],
     [["Front end", "React 19, TypeScript, Vite; hand-written CSS design system"],
      ["API", "Python, FastAPI, Uvicorn, python-multipart"],
      ["Media processing", "PyAV (bundled FFmpeg), OpenCV (YuNet), Pillow, NumPy"],
      ["Machine learning", "PyTorch 2 with CUDA, Hugging Face Transformers 5, safetensors"],
      ["Database", "MongoDB Atlas through the asynchronous PyMongo driver"],
      ["Evaluation and testing", "scikit-learn, Matplotlib, httpx (API tests), Playwright (browser tests)"]],
     [0.28, 0.72], "LL"),

    # ------------------------------------------------------------------ 4
    ("chapter", "Experimental Setup"),
    ("section", "Candidate Models"),
    ("p", "Seventeen open-source detectors were benchmarked (Table 4.1). CommunityForensics was evaluated both as a face model and as "
          "a whole-frame model. Four further candidates were excluded: Spectra-AASIST can only be loaded by executing its "
          "repository's own code, which was avoided for supply-chain safety; NYUAD's detector ships a broken preprocessor "
          "configuration; umm-maybe's AI-image detector is a 2022 model with pickle-only weights; and the KoreaPeter video models are "
          "gated."),
    ("table", "Candidate detectors. Chosen models are marked with an asterisk (*).",
     ["Modality", "Model (Hugging Face)", "Architecture"],
     [["Voice", "wasitaigeneratedcom/ai-voice-detector-small *", "XLS-R-300M + attentive head"],
      ["Voice", "Gustking/wav2vec2-large-xlsr-deepfake-audio-classification", "wav2vec2 XLS-R large"],
      ["Voice", "garystafford/wav2vec2-deepfake-voice-detector", "wav2vec2 XLS-R large"],
      ["Voice", "mo-thecreator/Deepfake-audio-detection", "wav2vec2-base"],
      ["Voice", "MelodyMachine/Deepfake-audio-detection-V2", "wav2vec2-base"],
      ["Face", "HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF *", "CLIP ViT-L/14 (GenD)"],
      ["Face", "yermandy/GenD_CLIP_L_14", "CLIP ViT-L/14 (GenD)"],
      ["Face", "prithivMLmods/Deep-Fake-Detector-v2-Model", "ViT-B/16"],
      ["Face", "prithivMLmods/deepfake-detector-model-v1", "SigLIP-B/16"],
      ["Face", "dima806/deepfake_vs_real_image_detection", "ViT-B/16"],
      ["Face", "Wvolf/ViT_Deepfake_Detection", "ViT-B/16"],
      ["Face / frame", "buildborderless/CommunityForensics-DeepfakeDet-ViT *", "ViT-S/16"],
      ["Frame", "dima806/ai_vs_human_generated_image_detection *", "ViT-B/16"],
      ["Frame", "haywoodsloan/ai-image-detector-deploy", "SwinV2"],
      ["Frame", "Organika/sdxl-detector", "Swin"],
      ["Frame", "Ateeqq/ai-vs-human-image-detector", "SigLIP"],
      ["Frame", "Smogy/SMOGY-Ai-images-detector", "Swin"]],
     [0.15, 0.58, 0.27], "LLL"),
    ("section", "Evaluation Datasets"),
    ("table", "Evaluation datasets. All samples were drawn with a fixed random seed (1234).",
     ["Dataset", "Content", "Real", "Fake"],
     [["Deepfake-Eval-2024 [3] (test protocol)", "Real-world audio deepfakes from social media, 2024", "125", "125"],
      ["ASVspoof 2019 LA [6] (evaluation)", "Classic text-to-speech and voice-conversion spoofing", "150", "150"],
      ["FaceForensics++ c23 [4] (official test split)", "Five face-manipulation methods, 8 videos each", "40", "40"],
      ["Celeb-DF v2 [5] (test frames)", "Celebrity face swaps; cross-dataset for all face models", "180", "250"],
      ["AI-generated video", "Veo 3, Sora 2, Kling, Wan 2 vs Pexels stock and FF++ originals", "60", "57"]],
     [0.33, 0.45, 0.11, 0.11], "LLRR"),
    ("section", "Metrics"),
    ("p", "The primary metric is the area under the ROC curve (**AUC**), which is threshold-free and insensitive to class balance. The "
          "**equal error rate** (EER) is the error rate at the threshold $\\tau^*$ where the false-positive and false-negative rates "
          "are equal:"),
    ("eq", r"\mathrm{EER} = \mathrm{FPR}(\tau^*) = \mathrm{FNR}(\tau^*)"),
    ("p", "Accuracy, balanced accuracy, precision, recall and F1 are reported at a threshold of 0.5. For the complete system, which "
          "communicates three verdict bands, four operational rates are also reported: the share of fakes *flagged* "
          "($P \\ge 0.65$), the share of fakes *missed* ($P < 0.35$), the share of genuine clips *cleared* ($P < 0.35$) and the share "
          "of genuine clips raising a *false alarm* ($P \\ge 0.65$)."),
    ("section", "Protocol"),
    ("bullets", [
        "**No training on test data.** Every dataset is either an official held-out split or a dataset the candidate was never trained "
        "on. GenD models were trained on FaceForensics++, so Celeb-DF is their fair test; several voice models were trained on "
        "ASVspoof, so Deepfake-Eval-2024 is the fair voice test.",
        "**Application-identical preprocessing.** Benchmarks call the same decoding, sampling, face-alignment and scoring code as the "
        "deployed application (audio is capped at 60 seconds per clip during benchmarking).",
        "**Honest calibration.** Every fitted parameter (frame ensemble, fusion weights, audio recalibration) is evaluated with "
        "stratified 5-fold cross-validation repeated over 5 seeds, and only out-of-fold predictions are reported.",
        "**Hardware.** All benchmarks ran on an NVIDIA RTX 4050 Laptop GPU; deployment latencies are reported for both GPU and CPU.",
    ]),

    # ------------------------------------------------------------------ 5
    ("chapter", "Results and Evaluation"),
    ("section", "Synthetic Voice Detection"),
    ("p", "Table 5.1 compares the five voice detectors. ASVspoof 2019 is nearly saturated – three models reach an AUC of at least "
          "0.999 – and therefore cannot separate them. The in-the-wild Deepfake-Eval-2024 benchmark separates them sharply: "
          "tropa-voice-mini reaches 0.928, while every other model falls to between 0.441 and 0.667. MelodyMachine V2, whose model card "
          "reports 99.7% accuracy, performs *below* chance on real-world audio."),
    ("table", "Voice detectors on Deepfake-Eval-2024 (real-world) and ASVspoof 2019.",
     ["Model", "DF-Eval AUC", "EER", "Acc.", "F1", "ASVspoof AUC", "Acc."],
     [["tropa-voice-mini", "**0.928**", "**0.164**", "**0.824**", "**0.828**", "1.000", "0.973"],
      ["Gustking XLS-R", "0.667", "0.392", "0.552", "0.364", "1.000", "0.980"],
      ["garystafford wav2vec2", "0.620", "0.416", "0.592", "0.386", "0.978", "0.800"],
      ["mo-thecreator wav2vec2", "0.558", "0.488", "0.560", "0.643", "1.000", "0.997"],
      ["MelodyMachine V2", "0.441", "0.564", "0.444", "0.491", "0.875", "0.703"]],
     [0.28, 0.13, 0.10, 0.10, 0.10, 0.17, 0.12], "LRRRRRR"),
    ("figure", F + "roc_audio_df24.png", "ROC curves of the voice detectors on Deepfake-Eval-2024.", 0.62),
    ("section", "Face-Forgery Detection"),
    ("p", "On the FaceForensics++ test split (Table 5.2) both GenD checkpoints exceed 0.96 AUC across all five manipulation methods, "
          "with FaceShifter the hardest (0.90–0.92). The six community ViT and SigLIP models score between 0.51 and 0.71 – close to "
          "chance – despite model-card accuracies of 92–99%."),
    ("table", "Face-forgery detectors on the FaceForensics++ c23 official test split (video level). Per-method AUC: DF = Deepfakes, "
              "F2F = Face2Face, FSh = FaceShifter, FS = FaceSwap, NT = NeuralTextures.",
     ["Model", "AUC", "EER", "Acc.", "F1", "DF", "F2F", "FSh", "FS", "NT"],
     [["GenD (HoopitAI)", "**0.982**", "**0.037**", "**0.938**", "**0.938**", "1.00", "1.00", "0.92", "1.00", "1.00"],
      ["GenD (official)", "0.961", "0.113", "0.912", "0.914", "0.97", "0.96", "0.90", "0.99", "0.98"],
      ["CommunityForensics", "0.707", "0.325", "0.550", "0.182", "0.66", "0.72", "0.74", "0.68", "0.74"],
      ["Wvolf ViT", "0.530", "0.537", "0.500", "0.524", "0.49", "0.52", "0.44", "0.65", "0.55"],
      ["prithiv SigLIP v1", "0.528", "0.525", "0.575", "0.673", "0.34", "0.57", "0.65", "0.41", "0.67"],
      ["dima806 ViT", "0.513", "0.575", "0.425", "0.410", "0.48", "0.48", "0.43", "0.66", "0.51"],
      ["prithiv ViT v2", "0.510", "0.487", "0.475", "0.533", "0.69", "0.33", "0.54", "0.53", "0.46"]],
     [0.22, 0.09, 0.09, 0.09, 0.09, 0.084, 0.084, 0.084, 0.084, 0.084], "LRRRRRRRRR"),
    ("p", "Because both GenD models were trained on FaceForensics++, Celeb-DF – which neither has seen – is the decisive test "
          "(Table 5.3, Figure 5.2). The ranking is preserved: the HoopitAI checkpoint reaches 0.953 AUC and the official checkpoint "
          "0.931, while the remaining models stay between 0.51 and 0.72."),
    ("table", "Face-forgery detectors on Celeb-DF v2 (cross-dataset, frame level).",
     ["Model", "AUC", "EER", "Acc.", "Bal. acc.", "Precision", "Recall", "F1"],
     [["GenD (HoopitAI)", "**0.953**", "0.114", "0.877", "0.892", "0.990", "0.796", "0.882"],
      ["GenD (official)", "0.931", "**0.110**", "**0.888**", "**0.901**", "0.981", "0.824", "**0.896**"],
      ["CommunityForensics", "0.716", "0.354", "0.426", "0.506", "1.000", "0.012", "0.024"],
      ["prithiv SigLIP v1", "0.572", "0.444", "0.577", "0.529", "0.599", "0.820", "0.693"],
      ["Wvolf ViT", "0.543", "0.479", "0.528", "0.521", "0.600", "0.564", "0.581"],
      ["prithiv ViT v2", "0.536", "0.500", "0.495", "0.513", "0.598", "0.404", "0.482"],
      ["dima806 ViT", "0.510", "0.500", "0.477", "0.488", "0.568", "0.420", "0.483"]],
     [0.24, 0.10, 0.10, 0.10, 0.11, 0.12, 0.11, 0.12], "LRRRRRRR"),
    ("figure", F + "face_models_auc.png", "AUC of the face models on FaceForensics++ (in-distribution for GenD) and Celeb-DF "
                                          "(cross-dataset for all). The dashed line marks chance.", 0.80),
    ("p", "Averaging the two GenD checkpoints was also evaluated (Table 5.4). The ensemble gives the lowest Celeb-DF EER, but its gains "
          "are within sampling noise and it doubles the inference cost; the single HoopitAI checkpoint, which has the highest AUC on "
          "both datasets, was therefore chosen."),
    ("table", "Single GenD checkpoints versus their average.",
     ["Variant", "Celeb-DF AUC", "EER", "Acc.", "F1", "FF++ AUC", "EER"],
     [["GenD (official)", "0.931", "0.110", "0.888", "0.896", "0.961", "0.113"],
      ["GenD (HoopitAI) – chosen", "**0.953**", "0.114", "0.877", "0.882", "**0.982**", "**0.037**"],
      ["Average of both", "0.946", "**0.104**", "**0.893**", "**0.900**", "0.978", "0.075"]],
     [0.30, 0.13, 0.10, 0.10, 0.10, 0.14, 0.13], "LRRRRRR"),
    ("section", "AI-Generated Video Detection"),
    ("p", "Detecting fully generated video from frames alone proved the hardest task (Table 5.5). The best single model, dima806's "
          "AI-vs-human ViT, ranks clips well (AUC 0.789) but its raw scores are compressed near zero – genuine clips average 0.05 and "
          "generated clips 0.13 – so it almost never crosses a 0.5 threshold. Ateeqq's detector assigns a mean score of 0.99 to "
          "*genuine* FaceForensics++ footage and is unusable for faces."),
    ("table", "Whole-frame detectors on 57 AI-generated and 60 genuine videos (8 frames per video, mean probability).",
     ["Model", "AUC", "EER", "Acc.", "Precision", "Recall", "F1"],
     [["dima806 AI-vs-human ViT", "**0.789**", "**0.282**", "0.521", "0.667", "0.035", "0.067"],
      ["CommunityForensics ViT", "0.727", "0.342", "**0.650**", "**0.900**", "0.316", "0.468"],
      ["haywoodsloan SwinV2", "0.680", "0.342", "**0.650**", "0.700", "0.491", "0.577"],
      ["Organika SDXL Swin", "0.627", "0.402", "0.581", "0.557", "0.684", "0.614"],
      ["Ateeqq SigLIP", "0.576", "0.514", "0.581", "0.546", "**0.825**", "**0.657**"],
      ["Smogy Swin", "0.549", "0.470", "0.564", "0.600", "0.316", "0.414"]],
     [0.32, 0.11, 0.11, 0.11, 0.12, 0.11, 0.12], "LRRRRRR"),
    ("p", "Combining the two strongest rankers with a logistic calibration layer (Equation 3.2) improves every metric, measured strictly "
          "out of fold (Table 5.6). The calibrated ensemble reaches an AUC of 0.794 and an accuracy of 73.5%, against 63–71% for "
          "either model calibrated alone. This remains the weakest of the three signals, which motivates the frame-only cap "
          "described in Section 3.5."),
    ("table", "Calibration of the AI-generated frame signal (5-fold cross-validation, out-of-fold predictions).",
     ["Frame signal", "AUC", "EER", "Accuracy", "Bal. acc.", "F1"],
     [["CommunityForensics, calibrated", "0.711", "0.402", "0.632", "0.630", "0.591"],
      ["dima806, calibrated", "0.744", "**0.273**", "0.709", "0.704", "0.630"],
      ["CommunityForensics + dima806, calibrated", "**0.794**", "0.282", "**0.735**", "**0.733**", "**0.699**"]],
     [0.42, 0.11, 0.11, 0.12, 0.12, 0.12], "LRRRRR"),
    ("section", "Diagnosing False Positives: Face Size"),
    ("p", "An early end-to-end run flagged genuine stock footage with unexpectedly high face scores. A per-face diagnostic over 740 "
          "genuine face crops (Figure 5.3) located the cause: GenD is unreliable on small faces. Of genuine faces smaller than 64 "
          "pixels, 95% scored above 0.5, and 74% of those between 64 and 96 pixels did; for faces of 128 pixels or more the rate falls "
          "to 11–17%. Detections with confidence below 0.9 behaved similarly (44–64%). The resulting gate – faces of at least 96 "
          "pixels with confidence of at least 0.9 – removes this failure mode, and frames are now sampled at up to 1920 pixels so "
          "that faces in high-resolution video are not shrunk below the gate."),
    ("figure", F + "face_size_fp.png", "Share of genuine faces that GenD scores above 0.5, by face size. Faces left of the dotted line "
                                      "are excluded by the gate.", 0.66),
    ("section", "Fusion and Calibration"),
    ("p", "Table 5.7 traces the fusion layer through three iterations, measured on all 167 benchmark videos. Replacing the hand-set "
          "rule with the calibrated logistic fusion raises the out-of-fold AUC from 0.896 to 0.924, cuts missed fakes from 8% to 3% "
          "and raises the share of genuine videos that are cleared from 54% to 67%."),
    ("table", "Evolution of the video fusion layer (all 167 videos). The calibrated row is out-of-fold.",
     ["Fusion rule", "AUC", "Fakes missed", "False alarms", "Real cleared", "Inconclusive"],
     [["v1: 0.65 × weighted mean + 0.35 × max (hand-set)", "0.896", "8%", "10%", "54%", "25%"],
      ["v2: v1 + face gating", "0.899", "9%", "7%", "64%", "24%"],
      ["v3: calibrated logistic fusion (out-of-fold)", "**0.924**", "**3%**", "10%", "**67%**", "**23%**"]],
     [0.42, 0.10, 0.12, 0.12, 0.12, 0.12], "LRRRRR"),
    ("p", "**A rejected shortcut.** A first stacked model also received binary indicators for whether each signal was present. It "
          "scored a higher out-of-fold AUC of 0.946, but it had learned a weight of +2.09 on *has audio*: in the benchmark, only the "
          "AI-generated clips carry soundtracks, so the presence of audio alone predicted *fake*. Deployed, that model would flag "
          "every genuine video that has sound. The indicators were removed, and the audio term was fixed from its own calibration on "
          "Deepfake-Eval-2024, which contains genuine speech. The lesson is that a metric which improves because of a dataset "
          "artefact is a defect, not a gain."),
    ("p", "**Audio recalibration.** Platt recalibration of the voice score barely changes its ranking but cuts false alarms on genuine "
          "real-world audio from 15% to 6% (Table 5.8). ASVspoof 2019, which was never used for fitting, confirms that nothing was lost."),
    ("table", "Effect of Platt recalibration on the voice signal.",
     ["Voice score", "AUC", "Accuracy", "False alarms", "Real cleared"],
     [["Raw score – Deepfake-Eval-2024", "**0.921**", "0.820", "15%", "77%"],
      ["Recalibrated – Deepfake-Eval-2024 (out-of-fold)", "0.914", "**0.848**", "**6%**", "**79%**"],
      ["Recalibrated – ASVspoof 2019 (held out)", "1.000", "0.970", "0%", "100%"]],
     [0.46, 0.12, 0.14, 0.14, 0.14], "LRRRR"),
    ("p", "**Frame-only cap.** When no usable faces or speech are present, only the frame signal remains. Capping its output at 0.64 "
          "(Table 5.9) lowers false alarms on genuine videos from 10% to 6% at identical accuracy, whereas a two-sided cap would also "
          "stop genuine clips from being cleared."),
    ("table", "Options for limiting the frame-only signal (all 167 videos).",
     ["Frame-only rule", "AUC", "Accuracy", "Fakes flagged", "False alarms", "Real cleared"],
     [["No cap", "0.932", "0.826", "69%", "10%", "79%"],
      ["Cap at 0.64 (deployed)", "0.928", "0.826", "58%", "**6%**", "**79%**"],
      ["Clamp to [0.36, 0.64]", "0.923", "0.826", "58%", "6%", "59%"]],
     [0.30, 0.11, 0.13, 0.15, 0.15, 0.16], "LRRRRR"),
    ("section", "End-to-End System Performance"),
    ("p", "Table 5.10 reports the complete deployed pipeline – decoding, sampling, gating, all detectors and fusion – on every "
          "benchmark. Because the fusion parameters were fitted on these clips, the video rows are in-sample; the cross-validated "
          "estimate for all video is an AUC of 0.924 (Table 5.7). The audio rows use only the Platt layer, and ASVspoof 2019 was "
          "never used for fitting."),
    ("table", "End-to-end performance of the deployed system.",
     ["Benchmark", "n", "AUC", "EER", "Acc.", "F1", "Flagged", "Cleared", "False alarm"],
     [["Video: FF++ face swaps vs real", "80", "**0.971**", "0.050", "0.912", "0.909", "80%", "95%", "5%"],
      ["Video: AI-generated vs real", "117", "**0.899**", "0.179", "0.795", "0.769", "42%", "75%", "7%"],
      ["Video: all", "167", "**0.928**", "0.161", "0.826", "0.838", "58%", "79%", "6%"],
      ["Audio: Deepfake-Eval-2024", "250", "**0.921**", "0.160", "0.848", "0.843", "80%", "79%", "6%"],
      ["Audio: ASVspoof 2019", "299", "**1.000**", "0.000", "0.970", "0.969", "93%", "100%", "0%"]],
     [0.27, 0.06, 0.09, 0.08, 0.08, 0.08, 0.11, 0.11, 0.12], "LRRRRRRRR"),
    ("figure", F + "roc_system.png", "ROC curves of the complete TrueSight pipeline.", 0.62),
    ("section", "Software Verification"),
    ("p", "An automated end-to-end test suite drives the running API with generated edge cases and real samples. All 27 checks pass, "
          "both with the in-memory store and against the live MongoDB Atlas cluster, on CPU and on GPU (Table 5.11)."),
    ("table", "End-to-end API test suite (27 checks, all passing).",
     ["Area", "Checks"],
     [["Service", "health and model readiness; configuration and limits; statistics endpoint"],
      ["Validation", "empty file; wrong extension; random bytes named .mp4; audio file in the video section; audio-only stream in "
                     "the video section; clip under 1 s; audio over 5 min; 26 MB audio (HTTP 413); missing file field; unknown kind"],
      ["Routing", "unknown and malformed analysis ids return 404; unknown API routes return JSON 404"],
      ["Graceful failure", "silent audio is accepted and then fails with a clear message"],
      ["Real media", "fake and genuine audio; face-swap and genuine video; AI-generated and stock video"],
      ["History and privacy", "per-browser history; client id never exposed; deletion only by the owning client"]],
     [0.22, 0.78], "LL"),
    ("p", "Further checks covered robustness. Stopping the database mid-session did not interrupt analysis; path-traversal "
          "requests were refused; all models loaded with the network disabled; and a headless-browser run (Playwright) performed "
          "real uploads, timeline hovering, the history dialogue and a 390-pixel mobile layout with no console errors and no "
          "horizontal overflow. Benchmarking itself uncovered five defects that would otherwise have reached users (Table 5.12)."),
    ("table", "Defects found by benchmarking and fixed before release.",
     ["Defect", "Effect", "Fix"],
     [["PyAV 19 removed an argument used when opening files", "No file could be decoded", "Updated the decode call"],
      ["OpenCV 5 removed the Haar cascade fallback", "Face detection crashed when YuNet was unavailable", "Bundled the YuNet model "
                                                                                                          "with the application"],
      ["Transformers 5 flattened the CLIP vision model", "GenD weights failed to load", "Version-tolerant loader"],
      ["Label schemes `ai/hum` and `dalle/real/sd`", "Fake class mis-identified", "Generalised label mapping with unit tests"],
      ["Asynchronous `aggregate()` not awaited", "Statistics endpoint crashed on Atlas", "Awaited the cursor correctly"]],
     [0.38, 0.32, 0.30], "LLL"),
    ("section", "Runtime Performance"),
    ("table", "End-to-end analysis time per clip, including upload, queueing and polling.",
     ["Clip", "CPU", "GPU (RTX 4050)"],
     [["Face-swap video, 14 s", "11–14 s", "5 s"],
      ["Genuine video, 13 s", "10–12 s", "3 s"],
      ["AI-generated video with speech, 8 s", "6–7 s", "3 s"],
      ["Stock video without faces or speech, 10 s", "5–6 s", "5 s"],
      ["Cloned-voice audio, 91 s", "20 s", "5 s"],
      ["Genuine speech, 19 s", "4 s", "1 s"],
      ["Model loading at start-up", "24 s", "33 s"]],
     [0.50, 0.25, 0.25], "LRR"),
    ("p", "On a GPU every demonstration clip completes within about five seconds, which keeps the interface responsive; the CPU "
          "fallback remains usable at 4–20 seconds per clip."),

    # ------------------------------------------------------------------ 6
    ("chapter", "System Demonstration"),
    ("p", "This chapter walks through the application as a user sees it. The interface follows a dark visual identity built from "
          "three colours – Midnight Black (#0B0B0C), Pure White (#FFFFFF) and Lime Green (#C6F432) – with serif display type and "
          "monospaced labels."),
    ("figure", F + "ui_hero.png", "Landing page: headline, live statistics and model status.", 0.92),
    ("figure", F + "ui_upload.png", "Video upload panel with formats, limits and drag-and-drop area. An identical audio panel "
                                    "sits below it.", 0.92),
    ("figure", F + "ui_video_result.png", "Result for a FaceForensics++ face-swap video: a 99% deepfake probability with high "
                                          "confidence, per-signal breakdown, timeline and the most suspicious faces.", 0.92),
    ("figure", F + "ui_audio_result.png", "Result for a cloned-voice recording from Deepfake-Eval-2024, with per-segment scores "
                                          "across the 91-second clip.", 0.92),
    ("figure", F + "ui_models.png", "Models section of the site, which reports the benchmark results to users.", 0.92),

    # ------------------------------------------------------------------ 7
    ("chapter", "Conclusion"),
    ("section", "Summary of Work"),
    ("p", "TrueSight is a complete deepfake detection system for video and audio. Seventeen open-source detectors were benchmarked on "
          "public datasets they were not trained on, and the three that generalised – GenD for faces, a calibrated CommunityForensics "
          "and dima806 ensemble for fully generated frames, and tropa-voice-mini for speech – were integrated into a pipeline whose "
          "preprocessing is identical in benchmarking and deployment. Their outputs are fused by a logistic layer fitted with "
          "cross-validation, with safeguards derived from failure analysis. The system is delivered as a web application with layered "
          "validation, an asynchronous job queue, GPU inference and privacy-preserving storage, and it is verified by automated API "
          "and browser tests."),
    ("section", "Key Findings"),
    ("bullets", [
        "**Finding 1: Reported accuracy does not transfer.** Models advertising 92–99% accuracy scored close to chance on held-out "
        "data; one voice model scored below chance. Model selection must be based on re-measured, cross-dataset performance.",
        "**Finding 2: Foundation-model detectors generalise.** GenD, which adapts a frozen CLIP backbone, kept 0.95 AUC on an unseen "
        "dataset, and an XLS-R-based voice detector kept 0.93 AUC on real-world 2024 deepfakes.",
        "**Finding 3: Failure analysis beats tuning.** A single diagnostic – false-positive rate by face size – explained most false "
        "alarms on genuine video and produced a simple, effective gate.",
        "**Finding 4: Calibration needs real negatives.** Fusion weights learned from a dataset in which only fakes carry audio "
        "encoded that artefact; fixing the audio term from real-world data avoided a system that would flag every genuine video "
        "with sound.",
        "**Finding 5: Fully generated video is the open problem.** The best frame-only signal reached 0.79 AUC; the soundtrack is "
        "currently the strongest evidence for generated clips.",
    ]),
    ("section", "Limitations"),
    ("bullets", [
        "Benchmark samples contain 80–550 items each, so AUC differences of about ±0.02 are within sampling noise.",
        "The fusion weights were fitted on the same video benchmark used for the final in-sample figures; the cross-validated AUC of "
        "0.924 is the more conservative estimate.",
        "Detection of fully generated video without faces or speech remains weak, and new generators may evade every detector.",
        "Heavy compression, filters, screen recordings and background music can shift scores.",
        "The system currently runs locally; hosting it publicly requires a server with about 4 GB of memory, ideally with a GPU.",
    ]),
    ("section", "Future Work"),
    ("enum", [
        "**Temporal modelling.** Add a video model that reasons across frames – for example lip–audio synchronisation – to strengthen "
        "detection of fully generated clips.",
        "**Larger and fresher benchmarks.** Extend the evaluation with newer generators and a larger in-the-wild video set, and "
        "re-run the selection periodically.",
        "**Fusion fitted on real deployment data.** Re-fit the fusion layer on a larger, more varied set of genuine videos, "
        "including genuine videos with speech.",
        "**Explainability.** Add per-face attention heat-maps so that users can see which regions drove the face score.",
        "**Hosting.** Deploy on a GPU-backed server with persistent storage so the service is available without a local machine.",
    ]),
    ("section", "Final Remarks"),
    ("p", "The central lesson of this project is that in machine learning for a safety-relevant task, measurement is the work. The "
          "most consequential decisions – which models to trust, which faces to ignore, which fusion weights to reject – came from "
          "testing claims against data that resembled real use, rather than from the claims themselves. Building TrueSight around "
          "that discipline produced a detector whose reported numbers can be reproduced, whose weaknesses are stated openly, and "
          "whose verdicts are deliberately conservative where the evidence is thin."),
]

REFERENCES = [
    "A. Yermakov et al., “Deepfake Detection that Generalizes Across Benchmarks,” in *Proc. IEEE/CVF Winter Conference on "
    "Applications of Computer Vision (WACV)*, 2026. arXiv:2508.06248.",
    "J. Park and A. Owens, “Community Forensics: Using Thousands of Generators to Train Fake Image Detectors,” in *Proc. IEEE/CVF "
    "Conference on Computer Vision and Pattern Recognition (CVPR)*, 2025. arXiv:2411.04125.",
    "N. A. Chandra et al., “Deepfake-Eval-2024: A Multi-Modal In-the-Wild Benchmark of Deepfakes Circulated in 2024,” "
    "arXiv:2503.02857, 2025.",
    "A. Rössler, D. Cozzolino, L. Verdoliva, C. Riess, J. Thies and M. Nießner, “FaceForensics++: Learning to Detect Manipulated "
    "Facial Images,” in *Proc. IEEE/CVF International Conference on Computer Vision (ICCV)*, 2019.",
    "Y. Li, X. Yang, P. Sun, H. Qi and S. Lyu, “Celeb-DF: A Large-Scale Challenging Dataset for DeepFake Forensics,” in *Proc. "
    "IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2020.",
    "X. Wang et al., “ASVspoof 2019: A Large-Scale Public Database of Synthesized, Converted and Replayed Speech,” *Computer Speech "
    "& Language*, vol. 64, 2020. arXiv:1911.01601.",
    "A. Baevski, H. Zhou, A. Mohamed and M. Auli, “wav2vec 2.0: A Framework for Self-Supervised Learning of Speech "
    "Representations,” in *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.",
    "A. Babu et al., “XLS-R: Self-Supervised Cross-Lingual Speech Representation Learning at Scale,” in *Proc. Interspeech*, 2022. "
    "arXiv:2111.09296.",
    "A. Radford et al., “Learning Transferable Visual Models from Natural Language Supervision,” in *Proc. International Conference "
    "on Machine Learning (ICML)*, 2021.",
    "A. Dosovitskiy et al., “An Image is Worth 16×16 Words: Transformers for Image Recognition at Scale,” in *Proc. International "
    "Conference on Learning Representations (ICLR)*, 2021.",
    "J. Platt, “Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods,” in *Advances "
    "in Large Margin Classifiers*, MIT Press, 1999.",
    "Z. Yan, Y. Zhang, X. Yuan, S. Lyu and B. Wu, “DeepfakeBench: A Comprehensive Benchmark of Deepfake Detection,” in *Advances in "
    "Neural Information Processing Systems (NeurIPS), Datasets and Benchmarks Track*, 2023.",
    "W. Wu, H. Peng and S. Yu, “YuNet: A Tiny Millisecond-level Face Detector,” *Machine Intelligence Research*, 2023.",
    "wasitaigenerated, “tropa-voice-mini (ai-voice-detector-small),” Hugging Face model card, "
    "huggingface.co/wasitaigeneratedcom/ai-voice-detector-small, 2026.",
    "N. M. Müller, P. Czempin, F. Dieckmann, A. Froghyar and K. Böttinger, “Does Audio Deepfake Detection Generalize?,” in *Proc. "
    "Interspeech*, 2022. arXiv:2203.16263.",
]
