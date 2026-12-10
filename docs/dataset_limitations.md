# AD.ADDER Dataset Limitations & Scope

1. **Pilot Corpus Scale:** An initial pilot of 50–100 short videos across five genres (unboxing, cooking, experiments, challenges, mystery/reveal) supports development, baseline comparison, and model prototyping, **not** universal cross-domain generalization.
2. **Offline Proxy Labels vs. Viewer Behavior:** Ground-truth annotations reflect human editorial judgment of pre-reveal curiosity and interruption risk. Offline metrics (Precision@K, Recall@K, NDCG@K, timestamp error) **do not** establish real-world viewer retention, click-through rate, or ad-revenue uplift without controlled A/B behavioral studies.
3. **Domain & Language Bias:** Initial prompts and lexical cues focus on English transcripts and five structured creator genres; scripted narratives, live sports, non-English speech, and multi-speaker podcasts require additional domain-specific annotations.
4. **Leakage Prevention:** Train, validation, and test splits are strictly partitioned by `video_id` (and `creator_id` when available). Overlapping windows or frames from the same video are never split across partitions.

