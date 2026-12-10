"""Curated zero-shot semantic prompts for anticipation, reveal, and interruption risk."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SemanticPrompt:
    """Named CLIP text prompt mapped to an anticipation/risk group."""

    prompt_id: str
    group: str  # anticipation | reveal | risk_sensitive | neutral
    text: str


DEFAULT_VISUAL_PROMPTS: tuple[SemanticPrompt, ...] = (
    # Pre-reveal / anticipation cues
    SemanticPrompt(
        "unboxing_opening",
        "anticipation",
        "a person opening a cardboard package or sealed box before revealing the item",
    ),
    SemanticPrompt(
        "hidden_object",
        "anticipation",
        "an object partially hidden inside a box or wrapping about to be unveiled",
    ),
    SemanticPrompt(
        "holding_mystery",
        "anticipation",
        "a person holding a mysterious covered object or container with anticipation",
    ),
    SemanticPrompt(
        "approaching_door",
        "anticipation",
        "a person approaching a closed door or entrance about to open it",
    ),
    SemanticPrompt(
        "cake_cutting_prep",
        "anticipation",
        "a knife approaching a decorated cake right before slicing it open",
    ),
    SemanticPrompt(
        "experiment_setup",
        "anticipation",
        "a person preparing a science experiment and waiting for the reaction",
    ),
    SemanticPrompt(
        "countdown_challenge",
        "anticipation",
        "people waiting in suspense for a challenge outcome or winner reveal",
    ),
    # Post-reveal / payoff cues
    SemanticPrompt(
        "product_reveal",
        "reveal",
        "a newly unboxed product held clearly in front of the camera",
    ),
    SemanticPrompt(
        "cake_interior_reveal",
        "reveal",
        "a sliced cake showing its colorful interior layers on a plate",
    ),
    SemanticPrompt(
        "experiment_result",
        "reveal",
        "a visible chemical reaction or completed experiment outcome",
    ),
    # High interruption-risk visual cues
    SemanticPrompt(
        "safety_warning",
        "risk_sensitive",
        "safety instructions, hazard warning, or protective equipment demonstration",
    ),
    SemanticPrompt(
        "tutorial_diagram",
        "risk_sensitive",
        "an educational diagram, whiteboard explanation, or detailed step-by-step code",
    ),
    SemanticPrompt(
        "emotional_moment",
        "risk_sensitive",
        "an emotional close-up conversation, crying, or deeply personal moment",
    ),
    SemanticPrompt(
        "intense_action",
        "risk_sensitive",
        "fast critical action sequence or active physical stunt in progress",
    ),
    # Neutral baseline
    SemanticPrompt(
        "casual_talking",
        "neutral",
        "a person speaking casually to the camera in a static room",
    ),
)

