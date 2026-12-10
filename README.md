# AD.ADDER — AI-Powered Anticipation-Aware Advertisement Placement System

AD.ADDER is a research- and engineering-grade multimodal temporal anticipation system for long-form MP4/MOV videos. Rather than placing ads on silence or raw shot cuts, it identifies **pre-reveal intervals where viewer curiosity/anticipation is established**, filters out **high interruption-risk moments** (safety warnings, critical instructions, emotional scenes, mid-word speech), and outputs ranked recommendations with explanations, preview clips, and JSON/CSV exports for human approval.

## Architecture & Pipeline

See [`docs/architecture.md`](docs/architecture.md), [`docs/annotation_guideline.md`](docs/annotation_guideline.md), [`docs/dataset_limitations.md`](docs/dataset_limitations.md), and [`docs/model_limitations.md`](docs/model_limitations.md).

```text
ad.adder/
├── backend/       # FastAPI service, SQLite persistence, schemas, background job worker
├── ml/            # Video, audio, CLIP/text features, candidates, Models A/B/C, ranking, training, eval
├── frontend/      # Streamlit MVP dashboard (Standalone Local ML or FastAPI Backend mode)
├── deploy/        # Optional Cloudflare Worker edge gateway template
├── configs/       # Central YAML configuration (configs/default.yaml)
├── scripts/       # CLI tools (check_env, analyse_video, annotate_dataset, train_models, run_evaluation)
├── docs/          # Architecture, annotation guidelines, dataset & model limitations
└── tests/         # Comprehensive unit & integration test suite
```

## Local Setup

1. **Install FFmpeg (`ffmpeg` & `ffprobe`)** and verify CUDA/CPU environment:
   ```powershell
   uv venv .venv --python 3.12 --seed
   uv pip install --python .\.venv\Scripts\python.exe torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu126
   uv pip install --python .\.venv\Scripts\python.exe -r requirements.txt
   .\.venv\Scripts\python.exe scripts/check_env.py
   ```
2. **Configure Environment:** Copy `.env.example` to `.env` (never commit `.env`; Gemini is disabled by default with `AD_ADDER_ENABLE_GEMINI=false`).

## CLI Workflows

* **Analyze a video end-to-end (Stages 1–6 + JSON/CSV + preview clips):**
  ```powershell
  .\.venv\Scripts\python.exe scripts/analyse_video.py --input path\to\video.mp4
  ```
* **Validate annotations & create leak-free video-level splits:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/annotate_dataset.py --input data\annotations\pilot.jsonl --out-splits-dir data\annotations\splits
  ```
* **Train Models A, B, and C with MLflow SQLite tracking:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/train_models.py --annotations data\annotations\pilot.jsonl --cache-manifest data\annotations\cache_map.json
  ```
* **Benchmark speed/VRAM & evaluate baselines vs. AD.ADDER:**
  ```powershell
  .\.venv\Scripts\python.exe scripts/run_evaluation.py --benchmark-video path\to\video.mp4 --out-json experiments\benchmark.json
  ```

## Running the Web App & API

* **FastAPI Backend:**
  ```powershell
  .\.venv\Scripts\uvicorn.exe backend.app.main:app --host 0.0.0.0 --port 8000
  ```
* **Streamlit Dashboard:**
  ```powershell
  .\.venv\Scripts\streamlit.exe run frontend/app.py
  ```
* **Docker Compose (Backend + Frontend):**
  ```powershell
  docker compose up --build
  ```

## Testing

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```
