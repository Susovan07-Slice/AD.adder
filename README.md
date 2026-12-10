# AD.ADDER — AI-Powered Anticipation-Aware Advertisement Placement System

AD.ADDER is a multimodal temporal anticipation and advertisement opportunity recommendation system for long-form videos (MP4/MOV). Instead of relying solely on silence or scene-cut detection, it identifies pre-reveal intervals where viewer anticipation is established, evaluates interruption risk, and recommends ranked advertisement timestamps with explanations and preview clips.

## Architecture Overview

AD.ADDER uses a coarse-to-fine pipeline designed to process long-form videos without running heavy deep-learning models on every frame:

1. **Stage 1 — Lightweight Scanning:** Metadata extraction, sparse frame sampling (configurable `2–5s`), scene detection (`PySceneDetect`), audio extraction (`FFmpeg`), chunked acoustic features (`Librosa`), and timestamped ASR (`Faster-Whisper`).
2. **Stage 2 — Candidate Generation:** Fuses transcript curiosity cues, audio buildup, visual dynamics, and scene boundaries into candidate windows.
3. **Stage 3 — Adaptive Sampling:** Dense frame sampling (`0.5–1.0s`) only around candidate intervals.
4. **Stage 4–5 — Deep Multimodal Analysis (Top-K):** CLIP visual-semantic embeddings, Model A (Event Anticipation), Model B (Ad Opportunity Prediction), Model C (Interruption Risk), and optional segment-only Gemini verification.
5. **Stage 6 — Final Ranking & Output:** Overlap deduplication, minimum ad spacing enforcement, explanation generation, preview clip cutting, and JSON/CSV export.

## Repository Structure

```text
ad.adder/
├── backend/         # FastAPI service, schemas, API routes, DB & job orchestration
├── ml/              # Independent multimodal ML pipeline & training/eval modules
│   ├── core/        # Config loader, GPU/CPU device manager, logging, safe paths
│   ├── services/    # Optional external advisor interfaces (Local fallback + Gemini)
│   └── ...          # Video, audio, features, anticipation, opportunity, risk, ranking
├── frontend/        # Streamlit dashboard (MVP)
├── configs/         # YAML configuration files
├── data/            # Raw videos (immutable), processed caches, samples, annotations
├── models/          # Saved checkpoints & model artifacts
├── experiments/     # Benchmark scripts & experiment outputs
├── scripts/         # CLI utilities (e.g. check_env.py, analyse_video.py)
├── docs/            # Architecture, dataset guidelines, limitations
└── tests/           # Unit and integration tests
```

## Quick Setup (Phase 0 & Phase 1)

1. Ensure `ffmpeg` and `ffprobe` are installed on `PATH` (or via WinGet).
2. Create and activate the `.venv` using `uv`:
   ```powershell
   uv venv .venv --python 3.12 --seed
   uv pip install --python .\.venv\Scripts\python.exe torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
   uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and keep API keys strictly in `.env` (optional Gemini is disabled by default via `AD_ADDER_ENABLE_GEMINI=false`).
4. Verify environment and run tests:
   ```powershell
   .\.venv\Scripts\python.exe scripts/check_env.py
   .\.venv\Scripts\python.exe -m pytest
   ```

