# TrueSight: status

The deepfake detector for video and audio is complete and runs on **localhost**. Cloud and tunnel deployment were removed at the user's request (2026-11-18).

## How to run
Double-click `start_local.bat`. It opens http://localhost:8000. Demo clips are in `demo_samples/`.

## Setup on this PC
- `backend/.venv` has CUDA PyTorch and runs on the RTX 4050, at about 1–5 s per clip.
- `backend/.env` holds the MongoDB Atlas URI (user `truesight`, cluster0.sfmebfd). It is verified, gitignored, and the 30-day TTL index exists.
- `frontend/dist` contains the built site, which the API serves at `/`.

## Verified
- E2E API tests (`backend/tests/e2e_api.py`) pass 27/27 on the GPU against the real Atlas cluster.
- A headless-browser run covered the upload, results, history and mobile layout.
- Benchmarks: see `benchmarks/REPORT.md`.
  - Video: AUC 0.928, 6% false alarms.
  - FF++: AUC 0.971.
  - Deepfake-Eval-2024 audio: AUC 0.921, accuracy 84.8%.
