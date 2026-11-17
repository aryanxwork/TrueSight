# TrueSight: deepfake detector for video and audio

Upload a video or audio clip and TrueSight returns a single **0–100% deepfake probability**: low means it's likely real, high means it's likely synthetic. Each result also shows a per-signal breakdown, a timeline of where the clip turns suspicious, and the most suspicious face crops. No sign-up is needed, and uploaded files are deleted as soon as the analysis finishes.

- **Frontend:** React 19 + Vite + TypeScript, styled with plain CSS design tokens (Midnight Black `#0B0B0C`, Pure White `#FFFFFF`, Lime `#C6F432`)
- **Backend:** FastAPI with a background job queue, PyAV for decoding (FFmpeg is bundled, so no system install is needed), and PyTorch + 🤗 Transformers for the models
- **Database:** MongoDB Atlas. Only results are stored, and they expire after 30 days via a TTL index. If the database is unreachable, the app falls back to in-memory storage.

---

## How the analysis works

Every model was chosen by benchmarking **17 open-source detectors** on public datasets they were not trained on. Full report: [`benchmarks/REPORT.md`](benchmarks/REPORT.md).

| Signal | What it catches | Model | Held-out result |
|---|---|---|---|
| **Face forgery** | Face swaps, reenactment, lip-sync | `HoopitAI/video-deepfake-detection-GenD_CLIP_L_14_FF`, based on the GenD method (WACV 2026) | AUC **0.953** on Celeb-DF (unseen), **0.982** on the FF++ test split |
| **AI-generated visuals** | Fully synthetic video (Sora, Veo, Kling, Wan…) | `CommunityForensics-DeepfakeDet-ViT` (CVPR 2025) + `dima806/ai_vs_human_generated_image_detection`, logistic-calibrated | AUC **0.794** (out-of-fold) |
| **Synthetic voice** | TTS and voice cloning (ElevenLabs etc.) | `wasitaigeneratedcom/ai-voice-detector-small` (tropa-voice-mini) | AUC **0.928** on Deepfake-Eval-2024 (real 2024 deepfakes), **1.000** on ASVspoof 2019 |

**End-to-end accuracy of the full app**

| Benchmark | AUC | Accuracy | False alarms on real clips |
|---|---|---|---|
| Face-swap videos (FF++ c23 test) | 0.971 | 91% | 5% |
| AI-generated videos (Veo 3, Sora 2, Kling, Wan 2) vs real | 0.899 | 80% | 7% |
| Real-world audio deepfakes (Deepfake-Eval-2024) | 0.921 | 85% | 6% |
| ASVspoof 2019 audio | 1.000 | 97% | 0% |

**Video pipeline**
1. Sample up to 16 frames at up to 1920 px.
2. Detect faces with OpenCV YuNet. Keep only faces that are at least 96 px with detector confidence of at least 0.9; smaller faces produced 74–95% false positives in testing.
3. Eye-align each face and take a 1.3× square crop, then score it with GenD. The video's face score is the mean across frames.
4. Score whole frames with the calibrated AI-generation ensemble.
5. Score the soundtrack with the voice model.
6. Fuse everything with a logistic layer fit on the benchmarks: `z = b + 1.60·logit(face) + 0.93·logit(frame) + logit(voice)`. A missing signal is neutral.
7. If only the AI-generation check could run, cap the result at *inconclusive*.

**Audio pipeline**
1. Decode to 16 kHz mono and trim silence.
2. Score 6-second windows with a 3-second hop.
3. Pool the top 30% of window logits.
4. Apply Platt calibration, fit on Deepfake-Eval-2024. This cuts false alarms from 15% to 6%.

**Verdicts:** under 35% = *likely authentic*, 35–65% = *inconclusive*, 65% and above = *likely deepfake*.

---

## Run on localhost

### Quick start (Windows, already set up on this PC)

1. Double-click **`start_local.bat`** in the project folder.
2. Wait about 30–60 seconds while the AI models load. The window prints `READY -> http://localhost:8000` and opens the site in your browser.
3. Keep that window open during the demo. Press **Ctrl+C**, or close the window, to stop.

The launcher:
- uses the NVIDIA GPU automatically when one is available (about 1–5 s per clip; the CPU fallback takes about 10–40 s);
- connects to MongoDB Atlas using `backend/.env`;
- serves the website and the API from one address.

### Demo clips

`demo_samples/` contains ready-made test files:

| File | Upload to | Expected result |
|---|---|---|
| `video_FAKE_faceswap.mp4` | Video | Likely deepfake (~99%) |
| `video_REAL_person.mp4` | Video | Likely authentic (~1%) |
| `video_FAKE_ai_generated_sora2.mp4` | Video | Likely deepfake. Fully AI-generated, caught by the frame and voice checks |
| `audio_FAKE_cloned_voice.mp3` | Audio | Likely deepfake (~94%) |
| `audio_REAL_speech.mp3` | Audio | Likely authentic (~10%) |

These come from research datasets (FaceForensics++, Deepfake-Eval-2024, Sora 2 samples) and are for local demos only. Don't redistribute them.

### Fresh setup on another machine

Requirements: Python 3.10+ and Node 18+. A GPU is optional.

```bash
# Backend
cd backend
python -m venv .venv
.venv/Scripts/activate                       # macOS/Linux: source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # NVIDIA GPU
#   or, CPU only: pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp .env.example .env                         # paste your MongoDB Atlas URI into MONGODB_URI
python scripts/download_models.py            # one-time, about 3 GB

# Website
cd ../frontend
npm install
npm run build
```

Then run `start_local.bat`. On macOS/Linux, run `cd backend && uvicorn app.main:app --port 8000` and open http://localhost:8000.

**Frontend development with hot reload:** run `npm run dev` in `frontend/`, then open http://localhost:5173. It proxies `/api` to the backend on port 8000.

---

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `MONGODB_URI` | *(empty → in-memory)* | Atlas connection string |
| `MONGODB_DB` | `truesight` | Database name (collection: `analyses`) |
| `RESULT_TTL_DAYS` | `30` | Days before results are auto-deleted; `0` keeps them forever |
| `VIDEO_MAX_MB` / `VIDEO_MAX_SECONDS` | `50` / `120` | Video upload limits |
| `AUDIO_MAX_MB` / `AUDIO_MAX_SECONDS` | `25` / `300` | Audio upload limits |
| `RATE_LIMIT_PER_HOUR` | `30` | Uploads per IP per hour |
| `MAX_QUEUE` | `20` | Maximum queued jobs before the API returns 503 |
| `FACE_MODEL`, `FRAME_MODEL`, `AUDIO_MODELS` | see `backend/app/config.py` | Swap detectors without code changes |
| `FUSION_*`, `AUDIO_CAL_*`, `FRAME_COEF`, `FRAME_INTERCEPT` | from `benchmarks/results/calibration.json` | Calibration; re-fit with `benchmarks/calibrate.py` |

## API

| Method | Path | Description |
|---|---|---|
| `POST` | `/api/analyze/{video\|audio}` | Multipart `file`; optional `X-Client-Id` header. Returns `202 {id, position}` |
| `GET` | `/api/analyses/{id}` | Status, stage, progress, result, and evidence thumbnails |
| `GET` | `/api/analyses?clientId=…` | This browser's recent scans |
| `DELETE` | `/api/analyses/{id}` | Delete a scan; requires the `X-Client-Id` header |
| `GET` | `/api/health`, `/api/config`, `/api/stats` | Status, limits and aggregate statistics |

Interactive docs are served at `/api/docs`.

**Validation layers**
- **Client:** extension, MIME type, size and duration checks.
- **Server, before reading the upload:** `Content-Length`, extension and content-type checks.
- **Server, while reading:** a streaming size cap.
- **Server, after saving:** a real decode probe with PyAV, a check that the expected stream exists, and duration bounds.
- **Abuse limits:** per-IP rate limiting and a bounded queue.

## Limitations

Deepfake detection is an arms race. Every model here was trained on specific generators, and accuracy drops on new ones or on heavily compressed, filtered or re-recorded media. TrueSight reports a probability, not proof.
