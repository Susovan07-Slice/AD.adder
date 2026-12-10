"""Streamlit MVP dashboard for AD.ADDER anticipation-aware ad recommendations."""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import altair as alt
import httpx
import pandas as pd
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CSV_COLUMNS: tuple[str, ...] = (
    "rank",
    "candidate_id",
    "recommended_timestamp_sec",
    "insertion_window_start_sec",
    "insertion_window_end_sec",
    "estimated_reveal_sec",
    "reveal_proximity_sec",
    "predicted_event",
    "event_probability",
    "anticipation_score",
    "opportunity_probability",
    "opportunity_category",
    "interruption_risk_score",
    "interruption_risk_category",
    "final_opportunity_score",
    "preview_clip_path",
    "explanation",
)


def format_timestamp(seconds: float) -> str:
    """Format seconds into MM:SS.s for timeline readability."""
    mins = int(seconds // 60)
    secs = seconds % 60.0
    return f"{mins:02d}:{secs:04.1f}"


def build_timeline_dataframe(recommendations: list[dict[str, Any]]) -> pd.DataFrame:
    """Create a tidy dataframe showing pre-reveal insertion windows vs. reveal points."""
    rows: list[dict[str, Any]] = []
    for rec in recommendations:
        rows.append(
            {
                "Rank": f"#{rec['rank']} ({rec['predicted_event']})",
                "rank_num": rec["rank"],
                "window_start": rec["insertion_window_start_sec"],
                "window_end": rec["insertion_window_end_sec"],
                "insert_ts": rec["recommended_timestamp_sec"],
                "reveal_ts": rec["estimated_reveal_sec"],
                "final_score": rec["final_opportunity_score"],
                "anticipation": rec["anticipation_score"],
                "opportunity": rec["opportunity_probability"],
                "risk": rec["interruption_risk_score"],
                "event": rec["predicted_event"],
            }
        )
    return pd.DataFrame(rows)


def recommendations_to_csv_bytes(recommendations: list[dict[str, Any]]) -> bytes:
    """Serialize recommendation dicts to UTF-8 CSV bytes."""
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(CSV_COLUMNS))
    writer.writeheader()
    for rec in recommendations:
        writer.writerow({col: rec.get(col, "") for col in CSV_COLUMNS})
    return buf.getvalue().encode("utf-8")


def _render_timeline_chart(recommendations: list[dict[str, Any]], duration_sec: float) -> None:
    df = build_timeline_dataframe(recommendations)
    if df.empty:
        st.info("No accepted ad placements met the configured thresholds.")
        return

    x_max = max(float(duration_sec or 1.0), float(df["reveal_ts"].max()) + 5.0)
    x_scale = alt.Scale(domain=[0, x_max])

    bars = (
        alt.Chart(df)
        .mark_bar(height=14, cornerRadius=4, color="#3b82f6", opacity=0.45)
        .encode(
            x=alt.X("window_start:Q", scale=x_scale, title="Video Timeline (seconds)"),
            x2="window_end:Q",
            y=alt.Y("Rank:N", sort=alt.EncodingSortField(field="rank_num", order="ascending")),
            tooltip=[
                "Rank:N",
                "insert_ts:Q",
                "reveal_ts:Q",
                "final_score:Q",
                "anticipation:Q",
                "opportunity:Q",
                "risk:Q",
            ],
        )
    )
    insert_pts = (
        alt.Chart(df)
        .mark_point(size=120, filled=True, color="#10b981")
        .encode(
            x=alt.X("insert_ts:Q", scale=x_scale),
            y="Rank:N",
            tooltip=["Rank:N", "insert_ts:Q", "final_score:Q"],
        )
    )
    reveal_pts = (
        alt.Chart(df)
        .mark_point(size=140, shape="diamond", filled=True, color="#f59e0b")
        .encode(
            x=alt.X("reveal_ts:Q", scale=x_scale),
            y="Rank:N",
            tooltip=["Rank:N", "reveal_ts:Q"],
        )
    )

    chart = (bars + insert_pts + reveal_pts).properties(
        height=max(160, 48 * len(df)),
        title="Pre-Reveal Ad Insertion Windows (Blue), Recommended Ad Cut (Green), Estimated Reveal (Amber)",
    )
    st.altair_chart(chart, use_container_width=True)


def _run_via_backend(
    backend_url: str,
    uploaded_bytes: bytes,
    filename: str,
    min_spacing: float,
    max_recs: int,
    min_opp: float,
    progress_bar: Any,
    status_box: Any,
) -> dict[str, Any]:
    with httpx.Client(base_url=backend_url.rstrip("/"), timeout=60.0) as client:
        resp = client.post(
            "/api/v1/videos/analyze",
            files={"file": (filename, uploaded_bytes, "video/mp4")},
            data={
                "min_ad_spacing_sec": str(min_spacing),
                "max_recommendations": str(max_recs),
                "min_opportunity_score": str(min_opp),
            },
        )
        resp.raise_for_status()
        job = resp.json()
        job_id = job["job_id"]

        while job["status"] in {"queued", "running"}:
            progress_bar.progress(min(1.0, max(0.0, float(job.get("progress", 0.0)))))
            status_box.info(f"[{job.get('stage')}] {job.get('message')}")
            time.sleep(1.0)
            poll = client.get(f"/api/v1/jobs/{job_id}")
            poll.raise_for_status()
            job = poll.json()

        if job["status"] == "failed":
            raise RuntimeError(job.get("error") or "Backend analysis job failed.")
        progress_bar.progress(1.0)
        status_box.success("Analysis completed via FastAPI backend.")
        return job


def _run_standalone_local(
    uploaded_bytes: bytes,
    filename: str,
    min_spacing: float,
    max_recs: int,
    min_opp: float,
    progress_bar: Any,
    status_box: Any,
) -> dict[str, Any]:
    from ml.core.config import load_config
    from ml.core.paths import safe_temp_dir
    from ml.ranking import analyze_video_end_to_end

    cfg = load_config()
    cfg.ranking.min_ad_spacing_sec = float(min_spacing)
    cfg.ranking.max_recommendations = int(max_recs)
    cfg.ranking.min_opportunity_score = float(min_opp)

    with safe_temp_dir("ad_adder_ui_") as td:
        local_video = td / Path(filename).name
        local_video.write_bytes(uploaded_bytes)

        def _on_progress(stage: str, pct: float, msg: str) -> None:
            progress_bar.progress(min(1.0, max(0.0, pct)))
            status_box.info(f"[{stage}] {msg}")

        res = analyze_video_end_to_end(
            video_path=local_video,
            cfg=cfg,
            generate_previews=True,
            progress_callback=_on_progress,
        )
    progress_bar.progress(1.0)
    status_box.success(f"Analysis completed in {res.total_time_sec:.1f}s ({res.device_used}).")
    return {
        "job_id": res.video_id[:12],
        "video_filename": res.video_artifacts.metadata.filename,
        "status": "completed",
        "duration_sec": res.video_artifacts.metadata.duration_sec,
        "recommendations": [r.to_dict() for r in res.ranking.recommendations],
        "rejected_candidates": [r.to_dict() for r in res.ranking.rejected_candidates],
        "summary": {
            "total_time_sec": res.total_time_sec,
            "device_used": res.device_used,
            "efficiency": res.candidate_artifacts.efficiency.to_dict(),
            "gemini_cost_usd": res.gemini_cost_usd,
        },
    }


def render_app() -> None:
    """Render the AD.ADDER Streamlit MVP interface."""
    st.set_page_config(page_title="AD.ADDER — Anticipation-Aware Ad Placement", layout="wide")
    st.title("AD.ADDER — Anticipation-Aware Advertisement Recommendation")
    st.caption(
        "Multimodal pre-reveal curiosity detection & interruption-risk gating. "
        "MVP recommends timestamps for human approval without modifying source video."
    )

    with st.sidebar:
        st.header("Analysis Settings")
        env_backend_url = os.getenv("AD_ADDER_BACKEND_URL", "").strip()
        default_mode_idx = 1 if env_backend_url else 0
        exec_mode = st.radio(
            "Execution Mode",
            options=["Standalone Local ML", "FastAPI Backend"],
            index=default_mode_idx,
        )
        backend_url = st.text_input(
            "FastAPI URL",
            value=env_backend_url or "http://127.0.0.1:8000",
        )
        min_spacing = st.number_input("Min Ad Spacing (sec)", min_value=0.0, value=180.0, step=15.0)
        max_recs = st.slider("Max Recommendations", min_value=1, max_value=15, value=8)
        min_opp = st.slider("Min Opportunity Score", min_value=0.0, max_value=1.0, value=0.35, step=0.05)

    uploaded = st.file_uploader("Upload MP4 or MOV Video", type=["mp4", "mov"])
    if uploaded is not None:
        video_bytes = uploaded.getvalue()
        st.subheader("Source Video Preview")
        st.video(video_bytes)

        if st.button("Analyze Video for Ad Placements", type="primary"):
            progress_bar = st.progress(0.0)
            status_box = st.empty()
            try:
                if exec_mode == "FastAPI Backend":
                    result = _run_via_backend(
                        backend_url,
                        video_bytes,
                        uploaded.name,
                        min_spacing,
                        max_recs,
                        min_opp,
                        progress_bar,
                        status_box,
                    )
                else:
                    result = _run_standalone_local(
                        video_bytes,
                        uploaded.name,
                        min_spacing,
                        max_recs,
                        min_opp,
                        progress_bar,
                        status_box,
                    )
                st.session_state["ad_adder_result"] = result
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")

    result = st.session_state.get("ad_adder_result")
    if not result:
        return

    recs: list[dict[str, Any]] = result.get("recommendations", [])
    rejected: list[dict[str, Any]] = result.get("rejected_candidates", [])
    summary: dict[str, Any] = result.get("summary") or {}
    eff: dict[str, Any] = summary.get("efficiency") or {}

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Recommended Placements", len(recs))
    m2.metric("Filtered / Rejected", len(rejected))
    m3.metric("Frames Skipped", f"{eff.get('frame_skip_ratio', 0.0) * 100:.1f}%")
    m4.metric("Total Runtime", f"{summary.get('total_time_sec', 0.0):.1f}s")

    st.subheader("Timeline: Insertion Windows vs. Upcoming Reveals")
    _render_timeline_chart(recs, float(result.get("duration_sec") or 0.0))

    if recs:
        st.subheader("Recommended Advertisement Timestamps")
        table_rows = [
            {
                "Rank": r["rank"],
                "Ad Timestamp": format_timestamp(r["recommended_timestamp_sec"]),
                "Insert Window": (
                    f"{format_timestamp(r['insertion_window_start_sec'])} - "
                    f"{format_timestamp(r['insertion_window_end_sec'])}"
                ),
                "Est. Reveal": format_timestamp(r["estimated_reveal_sec"]),
                "Event": r["predicted_event"],
                "Anticipation": r["anticipation_score"],
                "Opportunity": r["opportunity_probability"],
                "Risk": r["interruption_risk_score"],
                "Final Score": r["final_opportunity_score"],
            }
            for r in recs
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        st.subheader("Detailed Explanations & Preview Clips")
        for r in recs:
            title = (
                f"Rank #{r['rank']} | Insert at {format_timestamp(r['recommended_timestamp_sec'])} "
                f"(Reveal ~{format_timestamp(r['estimated_reveal_sec'])}) — "
                f"{r['predicted_event']} [Final Score: {r['final_opportunity_score']:.2f}]"
            )
            with st.expander(title, expanded=(r["rank"] == 1)):
                c1, c2 = st.columns([3, 2])
                with c1:
                    st.markdown(f"**Explanation:** {r['explanation']}")
                    st.markdown(
                        f"**Scores:** Anticipation `{r['anticipation_score']:.2f}` | "
                        f"Opportunity `{r['opportunity_probability']:.2f}` (`{r['opportunity_category']}`) | "
                        f"Interruption Risk `{r['interruption_risk_score']:.2f}` (`{r['interruption_risk_category']}`)"
                    )
                    st.caption(f"Model provenance: {r.get('model_provenance', {})}")
                    if r.get("advisor_note"):
                        st.caption(f"Advisor note: {r['advisor_note']}")
                with c2:
                    clip_p = r.get("preview_clip_path")
                    if clip_p and Path(clip_p).exists():
                        st.video(clip_p)
                    elif exec_mode == "FastAPI Backend" and clip_p:
                        clip_name = Path(clip_p).name
                        st.video(
                            f"{backend_url.rstrip('/')}/api/v1/jobs/{result['job_id']}/clips/{clip_name}"
                        )
                    else:
                        st.info("Preview clip not available.")

    if rejected:
        with st.expander(f"Audit Log: {len(rejected)} Rejected / Spaced Candidates"):
            st.dataframe(pd.DataFrame(rejected), use_container_width=True, hide_index=True)

    st.subheader("Export Recommendations")
    e1, e2 = st.columns(2)
    with e1:
        st.download_button(
            "Download JSON",
            data=json.dumps(result, indent=2).encode("utf-8"),
            file_name=f"{result.get('video_filename', 'ad_adder')}_recommendations.json",
            mime="application/json",
        )
    with e2:
        st.download_button(
            "Download CSV",
            data=recommendations_to_csv_bytes(recs),
            file_name=f"{result.get('video_filename', 'ad_adder')}_recommendations.csv",
            mime="text/csv",
        )


if __name__ == "__main__":
    render_app()

