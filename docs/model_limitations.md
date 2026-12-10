# AD.ADDER Model & System Limitations

1. **Pretrained Feature Extractors vs. Trained Task Models:**
   * OpenCLIP, Faster-Whisper, and Sentence-Transformers provide pretrained representations; they do **not** natively solve temporal event anticipation or ad-suitability prediction.
   * Until trained on human-verified annotations (`scripts/train_models.py`), Models A, B, and C operate in explicitly tagged baseline modes (`baseline_heuristic`, `rule_baseline`, `rule_risk_baseline`) recorded in every recommendation's `model_provenance`.
2. **Deferred Heavy Backbones (VideoMAE / YOLO / Pyannote / SAM 2):**
   * Per our computational efficiency design, VideoMAE, YOLO, and speaker diarization are intentionally omitted from the baseline MVP to stay within an 8 GB VRAM / CPU-fallback budget. Introduce them only when verified test-split evaluations show a measurable precision/recall bottleneck in fine-grained object interaction or multi-speaker overlap.
3. **Offline Evaluation vs. Viewer Behavior:**
   * Offline ranking metrics (`Precision@K`, `Recall@K`, `NDCG@K`, localization MAE) measure agreement with human-annotated pre-reveal windows. They do **not** validate real-world viewer retention, abandonment, or ad conversion uplift without live A/B behavioral experiments.
4. **Domain & Language Generalization:**
   * Current prompt banks and lexical patterns target English creator content (unboxing, cooking, experiments, challenges, mystery/reveal) and require domain expansion for non-English speech or specialized formats.
5. **External VLM Usage:**
   * `GeminiVideoAdvisor` is strictly optional (`AD_ADDER_ENABLE_GEMINI=false` by default), restricted to short trimmed candidate sub-clips under cost/count caps, and never serves as the final ad-placement decision engine.

