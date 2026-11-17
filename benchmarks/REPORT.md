# TrueSight model selection & benchmark report

_Last run: 2026-11-17 on an RTX 4050 Laptop GPU. All numbers are reproducible with the scripts in this folder._

## TL;DR

| Signal | Chosen model | Key held-out result | Runner-up |
|---|---|---|---|
| Synthetic voice | `wasitaigeneratedcom/ai-voice-detector-small` (tropa-voice-mini) | **AUC 0.928 / EER 16.4%** on Deepfake-Eval-2024 (real social-media deepfakes from 2024) | Gustking XLS-R: AUC 0.667 |
| Face forgery | `HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF` (GenD, CLIP ViT-L/14) | **AUC 0.953** on Celeb-DF v2 (never seen in training); 0.982 on the FF++ c23 test split | Official GenD (`yermandy/GenD_CLIP_L_14`): 0.931 / 0.961 |
| AI-generated video | CommunityForensics ViT + dima806 AI-vs-human ViT, logistic-calibrated | **AUC 0.794** out-of-fold on Veo 3 / Sora 2 / Kling / Wan 2 vs real footage | dima806 alone: 0.744; CommunityForensics alone: 0.711 |

**Main finding:** most popular Hugging Face "deepfake detectors" collapse to chance (AUC ≈ 0.5) outside their own training data, even though their model cards claim 92–99% accuracy. This includes the face and voice models we had originally shortlisted from those cards. Only models built for generalisation (GenD, tropa-voice-mini) held up.

## Protocol

- **Metrics:**
  - AUC is threshold-free and is the primary metric.
  - EER is the equal-error rate.
  - Accuracy, balanced accuracy, precision, recall and F1 are measured at a 0.5 threshold.
  - Latency is GPU milliseconds per item.
- **No training on test data.** Every dataset below is either an official held-out test split or a dataset the candidate was never trained on.
  - GenD models were trained on FF++, so Celeb-DF is their fair test.
  - Several audio models were trained on ASVspoof, so Deepfake-Eval-2024 is the fair audio test.
- **App-identical preprocessing:**
  - Audio is decoded with PyAV to 16 kHz mono and capped at 60 s per clip.
  - Video frames are sampled evenly.
  - Faces are found with YuNet, eye-aligned, and cropped square at 1.3×.
  - Video-level face score is the mean of frame probabilities, following the GenD protocol.
- **Calibration** of the frame ensemble used 5-fold stratified cross-validation. Only out-of-fold predictions are reported.
- **Datasets** were sampled with a fixed seed of 1234:

| Dataset | What | Size used |
|---|---|---|
| Deepfake-Eval-2024 (test protocol) | Real-world audio deepfakes from social media in 2024: music, many languages | 125 real + 125 fake files |
| ASVspoof 2019 LA (eval) | Classic TTS/VC spoofing | 150 + 150 |
| FaceForensics++ c23 (official test split) | Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter | 40 real + 40 fake videos |
| Celeb-DF v2 (test frames) | Celebrity face-swaps, cross-dataset | 180 real + 250 fake face frames |
| AI-generated video | Veo 3, Sora 2, Kling, Wan 2 vs Pexels stock + FF++ originals | 57 fake + 60 real videos |

**Not benchmarked:**
- `lab260/Spectra-AASIST`: it can only be loaded by executing the repo's own code, which we avoid for supply-chain safety. Its own card reports 17.2% EER on Deepfake-Eval-2024, behind tropa-voice-mini.
- `NYUAD-ComNets/...`: its preprocessor config is broken.
- `umm-maybe/AI-image-detector`: 2022 model, pickle-only weights.
- KoreaPeter models: gated.

## Results

See [`RESULTS_TABLES.md`](RESULTS_TABLES.md), generated from `results/*.json` by `make_report.py`.

## End-to-end pipeline

`bench.py system` runs the **actual app pipeline** on every clip: decoding, frame sampling, face gating, all detectors, and fusion. Verdict bands:
- Below 35%: *likely authentic*
- 35–65%: *inconclusive*
- 65% and above: *likely deepfake*

### Final (deployed) configuration

The fusion parameters were fit on these same clips, so these numbers are in-sample. The cross-validated numbers in the next table are the honest estimate.

| Benchmark | n | AUC | Accuracy | Fakes flagged | Real cleared | **False alarms on real** | Inconclusive |
|---|---|---|---|---|---|---|---|
| Video: FF++ face swaps vs real | 80 | **0.971** | 91.2% | 80% | 95% | **5%** | 8% |
| Video: AI-generated vs real | 117 | **0.899** | 79.5% | 42% | 75% | **7%** | 32% |
| Video: all | 167 | **0.928** | 82.6% | 58% | 79% | **6%** | 26% |
| Audio: Deepfake-Eval-2024 (real-world) | 250 | **0.921** | 84.8% | 80% | 79% | **6%** | 10% |
| Audio: ASVspoof 2019 (never used for fitting) | 299 | **1.000** | 97.0% | 93% | 100% | **0%** | 1% |

### Fusion: from hand-set to calibrated (5-fold out-of-fold, averaged over 5 seeds)

| Video fusion rule | AUC | Fakes missed (<35%) | Real cleared | Inconclusive |
|---|---|---|---|---|
| v1: hand-set `0.65·weighted-mean + 0.35·max` | 0.896 | 8% | 54% | 25% |
| v2: + face gating (≥96 px, detector confidence ≥0.9) | 0.899 | 9% | 64% | 24% |
| **v3: + calibrated logistic fusion (out-of-fold)** | **0.924** | **3%** | **67%** | 23% |

| Audio | AUC | Accuracy | False alarms on real |
|---|---|---|---|
| Raw voice score | 0.921 | 82.0% | 15% |
| **Platt-recalibrated (out-of-fold)** | 0.914 | **84.8%** | **6%** |

### Design decisions the benchmarks forced

1. **Model choice.** The first shortlist, picked from model cards (prithiv v2, MelodyMachine, garystafford), scored AUC 0.44–0.62 on held-out data. All three were replaced.
2. **Face gating.** On real faces smaller than 64 px, GenD scored above 0.5 for 95% of them; for 64–96 px it was 74%; for faces of 128 px and up it was 11–17%. See `results/diag_faces.json`. Small and low-confidence faces are now skipped, and frames are sampled at up to 1920 px.
3. **No presence features in fusion.** A first stacked model learned `has_audio ⇒ fake`, because only the AI-generated benchmark clips have soundtracks. Presence indicators were removed so a missing signal is neutral. The audio term is fixed from its own calibration on Deepfake-Eval-2024, which contains real speech.
4. **Prior correction.** The fitted intercept was shifted by the benchmark's log-odds of fake (+0.326) so production does not assume 58% of uploads are fake.
5. **Frame-only cap.** When only the AI-generation check can run (no usable faces or speech), the score is capped at 64%, i.e. "inconclusive". On real footage this cut false alarms from 10% to 6% with no loss of accuracy.
6. **Bugs caught by benchmarking:**
   - PyAV 19 dropped the `metadata_errors` argument, so every decode failed.
   - OpenCV 5 dropped `CascadeClassifier`; YuNet is now bundled.
   - transformers 5 flattened `CLIPVisionModel`.
   - AI-vs-human label schemes `ai/hum` and the three-class `dalle/real/sd` weren't mapped.
   - PyMongo's async `aggregate()` is a coroutine.

Calibration parameters are in `results/calibration.json` and are the defaults in `backend/app/config.py` (`FUSION_*`, `AUDIO_CAL_*`, `FRAME_*`).

## Reproduce

```bash
cd benchmarks
python -m venv .venv-gpu && .venv-gpu/Scripts/pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv-gpu/Scripts/pip install "transformers>=5.4,<6" huggingface_hub safetensors av numpy opencv-python-headless Pillow scikit-learn pandas pyarrow soundfile python-dotenv
.venv-gpu/Scripts/python download_data.py           # ~1.5 GB of evaluation samples
.venv-gpu/Scripts/python bench.py audio && .venv-gpu/Scripts/python bench.py ffpp && .venv-gpu/Scripts/python bench.py faces && .venv-gpu/Scripts/python bench.py aigen
.venv-gpu/Scripts/python face_ensemble.py && .venv-gpu/Scripts/python frame_ensemble.py
.venv-gpu/Scripts/python bench.py system            # full app pipeline + fusion
.venv-gpu/Scripts/python make_report.py
```

## Limitations

- Sample sizes are 80–550 items per benchmark, so small AUC differences (±0.02) are within noise.
- The AI-generated-video signal is the weakest (AUC ≈ 0.79). Detecting fully synthetic video from frames alone is an open research problem, and new generators keep appearing.
- Results reflect the generators in these datasets. Newer voice-cloning or video models may evade detection.
