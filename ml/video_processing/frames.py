"""Sparse and adaptive dense frame sampling with original-timeline timestamps."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2

from ml.core.exceptions import MediaProcessingError


@dataclass(frozen=True)
class SampledFrame:
    """Metadata for a single sampled video frame."""

    frame_index: int
    timestamp_sec: float
    path: str
    width: int
    height: int
    sampling_mode: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize frame metadata to a JSON-compatible dictionary."""
        return asdict(self)


def _resize_frame(frame: Any, target_height: int) -> Any:
    """Resize a BGR frame proportionally to ``target_height`` if larger."""
    orig_h, orig_w = frame.shape[:2]
    if orig_h <= target_height or target_height <= 0:
        return frame
    scale = target_height / float(orig_h)
    new_w = max(2, int(round(orig_w * scale)))
    # Keep even width for downstream codec compatibility if reused
    if new_w % 2 != 0:
        new_w += 1
    return cv2.resize(frame, (new_w, target_height), interpolation=cv2.INTER_AREA)


def sample_sparse_frames(
    video_path: Path,
    output_dir: Path,
    fps: float,
    duration_sec: float,
    interval_sec: float = 3.0,
    target_height: int = 360,
    jpeg_quality: int = 85,
) -> list[SampledFrame]:
    """Sample sparse frames across the entire video at ``interval_sec`` steps.

    Uses direct frame-index seeking so long-form videos do not decode every
    intermediate frame. All timestamps refer to the original video timeline.
    """
    if fps <= 0.0 or duration_sec <= 0.0:
        raise MediaProcessingError("fps and duration_sec must be positive for frame sampling.")
    if interval_sec <= 0.0:
        raise MediaProcessingError("interval_sec must be positive.")

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaProcessingError(f"OpenCV failed to open video for sampling: {video_path}")

    sampled: list[SampledFrame] = []
    seen_indices: set[int] = set()
    try:
        t = 0.0
        while t < duration_sec:
            frame_idx = int(round(t * fps))
            if frame_idx in seen_indices:
                t += interval_sec
                continue
            seen_indices.add(frame_idx)

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            actual_ts = round(frame_idx / fps, 4)
            resized = _resize_frame(frame, target_height)
            out_name = f"sparse_{frame_idx:08d}_{actual_ts:.2f}s.jpg"
            out_path = output_dir / out_name
            cv2.imwrite(
                str(out_path),
                resized,
                [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
            )
            h, w = resized.shape[:2]
            sampled.append(
                SampledFrame(
                    frame_index=frame_idx,
                    timestamp_sec=actual_ts,
                    path=str(out_path),
                    width=w,
                    height=h,
                    sampling_mode="sparse",
                )
            )
            t += interval_sec
    finally:
        cap.release()

    return sampled


def sample_frames_in_intervals(
    video_path: Path,
    output_dir: Path,
    intervals: list[tuple[float, float]],
    fps: float,
    duration_sec: float,
    interval_sec: float = 0.75,
    target_height: int = 360,
    jpeg_quality: int = 85,
) -> list[SampledFrame]:
    """Perform dense adaptive sampling strictly within candidate ``intervals``.

    Seeks once to the start of each interval and steps sequentially through
    the local window to preserve timestamp precision without scanning the whole video.
    """
    if fps <= 0.0 or duration_sec <= 0.0:
        raise MediaProcessingError("fps and duration_sec must be positive.")
    if interval_sec <= 0.0:
        raise MediaProcessingError("interval_sec must be positive.")
    if not intervals:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise MediaProcessingError(f"OpenCV failed to open video for dense sampling: {video_path}")

    step_frames = max(1, int(round(interval_sec * fps)))
    sampled: list[SampledFrame] = []
    seen_indices: set[int] = set()

    try:
        for raw_start, raw_end in sorted(intervals):
            start_sec = max(0.0, raw_start)
            end_sec = min(duration_sec, raw_end)
            if end_sec <= start_sec:
                continue

            start_idx = int(round(start_sec * fps))
            end_idx = int(round(end_sec * fps))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_idx)

            cur_idx = start_idx
            while cur_idx <= end_idx:
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                if (cur_idx - start_idx) % step_frames == 0 and cur_idx not in seen_indices:
                    seen_indices.add(cur_idx)
                    actual_ts = round(cur_idx / fps, 4)
                    resized = _resize_frame(frame, target_height)
                    out_name = f"dense_{cur_idx:08d}_{actual_ts:.2f}s.jpg"
                    out_path = output_dir / out_name
                    cv2.imwrite(
                        str(out_path),
                        resized,
                        [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
                    )
                    h, w = resized.shape[:2]
                    sampled.append(
                        SampledFrame(
                            frame_index=cur_idx,
                            timestamp_sec=actual_ts,
                            path=str(out_path),
                            width=w,
                            height=h,
                            sampling_mode="dense",
                        )
                    )
                cur_idx += 1
    finally:
        cap.release()

    return sampled

