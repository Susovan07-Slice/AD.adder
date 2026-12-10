# AD.ADDER System Architecture

## 1. Coarse-to-Fine Multimodal Pipeline (Stages 1–6)

AD.ADDER avoids frame-by-frame deep learning on long-form videos by combining sparse scanning, multimodal candidate fusion, adaptive dense sampling, and task-specific prediction:

1. **Stage 1 — Lightweight Scanning (`ml/video_processing/`, `ml/audio_processing/`, `ml/feature_extraction/`):**
   * Extracts normalized metadata via `ffprobe` / OpenCV (`metadata.json`).
   * Extracts `16 kHz` mono PCM audio via FFmpeg (`audio.wav`), skipping cleanly if silent/no-audio.
   * Samples sparse frames (`sparse_interval_sec: 3.0s`) resized to `360p` without decoding full streams into RAM.
   * Detects shot boundaries via PySceneDetect (`scenes.json`).
   * Computes chunked Librosa acoustic features (`30s` blocks, `0.5s` hop: RMS, delta, onset strength, spectral centroid/flux, ZCR, buildup cue).
   * Runs Faster-Whisper ASR (`vad_filter=True`, `word_timestamps=True`) with automatic CUDA `int8_float16` → CPU `int8` fallback (`transcript.json`).
   * Extracts batched OpenCLIP (`ViT-B-32`) frame embeddings (`float16`) and zero-shot prompt similarities plus `all-MiniLM-L6-v2` transcript embeddings.
   * Caches every artifact keyed by `(video_sha256, stage_config_hash)`.

2. **Stage 2 — Candidate Generation (`ml/event_detection/`):**
   * Aligns visual anticipation, visual change, scene proximity, acoustic buildup, and transcript curiosity/risk cues onto a `1.0s` timeline grid.
   * Selects peaks via `merge_gap_sec` non-maximum suppression and expands `[peak - 12s, peak + 8s]` candidate windows (`top_k_candidates: 15`).

3. **Stage 3 — Adaptive Dense Sampling:**
   * Merges overlapping candidate intervals and samples dense frames (`dense_interval_sec: 0.75s`) strictly inside those intervals (`tag="dense"` CLIP features).

4. **Stage 5 — Task-Specific Prediction Models:**
   * **Model A (`ml/anticipation/`):** `EventAnticipationTransformer` (PyTorch `TransformerEncoder`) predicting upcoming event class, probability, reveal timestamp, and anticipation score (`trained_transformer` when a verified checkpoint exists, otherwise explicitly tagged `baseline_heuristic`).
   * **Model B (`ml/ad_scoring/`):** `OpportunityXGBBaseline` & calibrated PyTorch `AdOpportunityNet` predicting ad suitability and anchoring `recommended_insertion_window` strictly prior to `estimated_reveal_sec`.
   * **Model C (`ml/interruption_risk/`):** `RiskClassifierBaseline` & safety/dialogue/continuity analyzer rejecting safety-critical, educational, emotional, critical-action, or mid-word dialogue breaks even at high suspense.

5. **Stage 6 — Final Ranking, Previews & Export (`ml/ranking/`):**
   * Deduplicates overlaps, enforces configurable `min_ad_spacing_sec` (`180s`), cuts preview MP4 clips via FFmpeg, runs optional capped `GeminiVideoAdvisor` (disabled by default; `LocalAdvisor` fallback), and exports `recommendations.json` + `recommendations.csv`.

## 2. Service & Storage Layer

* **FastAPI Backend (`backend/app/`):** Async-safe background `ThreadPoolExecutor` job runner, SQLite persistence (`jobs`, `recommendations`, `rejected_candidates`), upload filename sanitization, clip streaming, and JSON/CSV export endpoints.
* **Streamlit Dashboard (`frontend/app.py`):** Interactive timeline chart (`insertion_window` vs. `estimated_reveal`), score/explanation inspector, rejected-candidate audit table, preview clip playback, and JSON/CSV downloads.
* **Experiment Tracking (`ml/training/` & `ml/evaluation/`):** SQLite-backed MLflow tracking, strict video/creator-level dataset splitting (`assert_zero_video_leakage`), and Precision@K / Recall@K / NDCG@K / localization / latency / VRAM evaluation.

