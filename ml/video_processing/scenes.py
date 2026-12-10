"""Shot and scene boundary detection using PySceneDetect."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from scenedetect import ContentDetector, SceneManager, open_video

from ml.core.exceptions import MediaProcessingError


@dataclass(frozen=True)
class SceneSegment:
    """Detected continuous shot/scene mapped to the original video timeline."""

    scene_index: int
    start_sec: float
    end_sec: float
    duration_sec: float
    start_frame: int
    end_frame: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize scene segment to a JSON-compatible dictionary."""
        return asdict(self)


def detect_scenes(
    video_path: Path,
    duration_sec: float,
    fps: float,
    threshold: float = 27.0,
    min_scene_len_sec: float = 1.0,
    downscale_factor: int = 2,
) -> list[SceneSegment]:
    """Detect shot boundaries using PySceneDetect's ContentDetector.

    Falls back to a single continuous scene spanning ``[0, duration_sec]``
    when no sharp transitions exceed ``threshold``.
    """
    try:
        video = open_video(str(video_path))
        scene_manager = SceneManager()
        if downscale_factor > 1:
            scene_manager.downscale = downscale_factor
        min_frames = max(1, int(round(min_scene_len_sec * max(fps, 1.0))))
        scene_manager.add_detector(
            ContentDetector(threshold=threshold, min_scene_len=min_frames)
        )
        scene_manager.detect_scenes(video=video, show_progress=False)
        scene_list = scene_manager.get_scene_list()
    except Exception as exc:
        raise MediaProcessingError(f"Scene detection failed for {video_path}: {exc}") from exc

    if not scene_list:
        total_frames = max(1, int(round(duration_sec * max(fps, 1.0))))
        return [
            SceneSegment(
                scene_index=0,
                start_sec=0.0,
                end_sec=round(duration_sec, 4),
                duration_sec=round(duration_sec, 4),
                start_frame=0,
                end_frame=total_frames,
            )
        ]

    segments: list[SceneSegment] = []
    for idx, (start_tc, end_tc) in enumerate(scene_list):
        start_s = round(float(start_tc.seconds), 4)
        end_s = round(float(end_tc.seconds), 4)
        segments.append(
            SceneSegment(
                scene_index=idx,
                start_sec=start_s,
                end_sec=end_s,
                duration_sec=round(max(0.0, end_s - start_s), 4),
                start_frame=int(start_tc.frame_num),
                end_frame=int(end_tc.frame_num),
            )
        )
    return segments

