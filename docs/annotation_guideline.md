# AD.ADDER Annotation Guidelines

## 1. Objective
Annotators mark intervals where **viewer curiosity/anticipation has been established immediately before an interesting reveal or outcome**, and assess whether inserting an advertisement in that pre-reveal window is suitable or too disruptive.

## 2. Event Categories
* `unboxing_reveal` — Box/package opened or held before product/contents are shown.
* `cooking_reveal` — Cutting a cake, opening an oven/lid, or plating before interior/final reveal.
* `experiment_result` — Setup finished, countdown or wait immediately before reaction/measurement.
* `challenge_outcome` — Final scoring, envelope opening, or winner announcement approaching.
* `mystery_reveal` — Approaching a closed door, covered item, or secret location before reveal.
* `no_upcoming_event` — Negative control (silent pause, idle talking, or abrupt cut with no anticipation).

## 3. Timestamp Rules
1. `anticipation_start <= anticipation_end <= reveal_timestamp`.
2. `ideal_insertion_start <= ideal_insertion_end <= reveal_timestamp` (never place the ad *after* the reveal).
3. All timestamps must reference the **original unedited video timeline** in seconds.

## 4. Suitability & Interruption Risk Labels
* `ad_suitability`:
  * `0`: Unsuitable (silence with zero curiosity, post-reveal, or high disruption)
  * `1`: Weak (mild interest, narrow window)
  * `2`: Good (clear pre-reveal anticipation, low disruption)
  * `3`: Ideal (strong curiosity peak, natural visual/dialogue pause before payoff)
* `interruption_risk`: `low`, `medium`, or `high` (must mark `high` for safety instructions, medical/emergency steps, critical educational explanations, emotional/grief moments, or mid-word critical dialogue — even if suspense is high).
* `event_importance`: `1` (minor) to `5` (central climax).

## 5. Provenance & Human Verification
* Model- or Gemini-assisted pre-labels must set `annotation_source` to `"gemini_assisted"` or `"heuristic_assisted"` and `verified_by_human: false`.
* Training and evaluation strictly consume `verified_by_human: true` records.

