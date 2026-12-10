"""Optional segment-only Google Gemini video advisor with strict usage/cost guardrails."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

from ml.core.config import GeminiConfig
from ml.core.exceptions import ExternalServiceError
from ml.core.logging import get_logger
from ml.services.advisor import CandidateAdvice


# Conservative rough USD estimate per 1M tokens for Gemini Flash-tier tracking
_INPUT_USD_PER_1M = 0.30
_OUTPUT_USD_PER_1M = 1.20


class GeminiVideoAdvisor:
    """Optional ``VideoUnderstandingAdvisor`` backed by ``google-genai``.

    Only analyzes short trimmed candidate clips when explicitly enabled and
    within per-video clip, duration, and USD budget limits.
    """

    def __init__(
        self,
        config: GeminiConfig,
        client_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self.config = config
        self._client_factory = client_factory
        self._client: Any | None = None
        self.calls_made: int = 0
        self.total_estimated_cost_usd: float = 0.0
        self.usage_records: list[dict[str, Any]] = []
        self._logger = get_logger("ad_adder.gemini_advisor")

    @property
    def name(self) -> str:
        return f"gemini:{self.config.model}"

    def _get_client(self) -> Any:
        if not self.config.enabled:
            raise ExternalServiceError("Gemini advisor is disabled in configuration.")
        api_key = os.getenv("GEMINI_API_KEY", "").strip()
        if not api_key:
            raise ExternalServiceError("GEMINI_API_KEY environment variable is not set.")
        if self._client is None:
            if self._client_factory is not None:
                self._client = self._client_factory(api_key)
            else:
                from google import genai

                self._client = genai.Client(api_key=api_key)
        return self._client

    def describe_candidate_segment(
        self,
        clip_path: Path,
        transcript_excerpt: str,
        start_sec: float,
        end_sec: float,
    ) -> CandidateAdvice:
        """Analyze a short trimmed candidate sub-clip within configured budget limits."""
        if not self.config.enabled:
            raise ExternalServiceError("GeminiVideoAdvisor called while disabled.")
        if self.calls_made >= self.config.max_clips_per_video:
            raise ExternalServiceError(
                f"Gemini clip budget exceeded ({self.calls_made}/{self.config.max_clips_per_video})."
            )
        if self.total_estimated_cost_usd >= self.config.max_estimated_cost_usd_per_video:
            raise ExternalServiceError(
                f"Gemini USD budget exceeded (${self.total_estimated_cost_usd:.4f})."
            )

        clip_dur = max(0.0, end_sec - start_sec)
        if clip_dur > self.config.max_clip_duration_sec + 1e-3:
            raise ExternalServiceError(
                f"Candidate clip duration {clip_dur:.2f}s exceeds cap "
                f"{self.config.max_clip_duration_sec:.2f}s."
            )
        if not clip_path.exists():
            raise ExternalServiceError(f"Candidate clip not found: {clip_path}")

        client = self._get_client()
        t0 = time.perf_counter()
        uploaded = None
        try:
            uploaded = client.files.upload(file=str(clip_path))
            prompt = (
                "Analyze this short video candidate window for viewer anticipation before a reveal. "
                "Respond strictly as compact JSON with keys: event_summary, curiosity_cue, "
                "suggested_risk_note.\n"
                f"Window: [{start_sec:.2f}s - {end_sec:.2f}s]. "
                f"Transcript excerpt: {transcript_excerpt[:400]}"
            )
            response = client.models.generate_content(
                model=self.config.model,
                contents=[uploaded, prompt],
            )
            raw_text = (getattr(response, "text", None) or "").strip()
            usage = getattr(response, "usage_metadata", None)
            in_tok = int(getattr(usage, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(usage, "candidates_token_count", 0) or 0)
            est_cost = (in_tok / 1_000_000.0) * _INPUT_USD_PER_1M + (
                out_tok / 1_000_000.0
            ) * _OUTPUT_USD_PER_1M

            self.calls_made += 1
            self.total_estimated_cost_usd += est_cost
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.usage_records.append(
                {
                    "clip_path": clip_path.name,
                    "clip_duration_sec": round(clip_dur, 2),
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "estimated_cost_usd": round(est_cost, 6),
                    "latency_ms": latency_ms,
                }
            )

            parsed = _parse_json_response(raw_text)
            return CandidateAdvice(
                event_summary=str(parsed.get("event_summary") or raw_text[:200]),
                curiosity_cue=str(parsed.get("curiosity_cue") or "gemini_verified"),
                suggested_risk_note=str(parsed.get("suggested_risk_note") or "reviewed"),
                source=self.name,
                estimated_cost_usd=round(est_cost, 6),
                metadata={"latency_ms": latency_ms, "input_tokens": in_tok, "output_tokens": out_tok},
            )
        except ExternalServiceError:
            raise
        except Exception as exc:
            raise ExternalServiceError(f"Gemini candidate verification failed: {exc}") from exc
        finally:
            if uploaded is not None:
                try:
                    file_name = getattr(uploaded, "name", None)
                    if file_name:
                        client.files.delete(name=file_name)
                except Exception as cleanup_exc:
                    self._logger.debug("Failed to delete temporary Gemini file: %s", cleanup_exc)


def _parse_json_response(raw_text: str) -> dict[str, Any]:
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = [ln for ln in cleaned.splitlines() if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else {}
    except json.JSONDecodeError:
        return {}

